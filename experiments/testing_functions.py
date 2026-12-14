import random
import pandas as pd
import statistics
import time

import gap_extension
import helpers

conf_path = '../data/' + helpers.CONF_FILENAME
seq_path = '../data/' + helpers.SEQ_FILENAME

NUCS = ['A', 'C', 'G', 'T']

def generate_dbsection(db, start, length):
    # generates a concrete (non-probabilistic) section of the db according to the probabilities
    # no substitutions or indels, this is a possible section of the db sequence, not a realistic query

    section = []
    for i in range(length):
        section.append(random.choices(NUCS, db.iloc[start + i])[0])

    return section


def generate_query(db, start, length, query_params):
    # generates a query from the database using the nucleotide probabilities and performing substitutions & indels

    subs_prob, del_prob, ins_prob = query_params

    query = []
    db_pos = start
    
    while len(query) < length:
        if db_pos >= db.shape[0]:
            print("Warning: returning shorter sequence due to reaching the end of the database")
            return query

        nuc = random.choices(NUCS, db.iloc[db_pos])[0]
        # print('\n query pos ', len(query), 'db pos ', db_pos, 'nuc ', nuc, end=' ')

        action = random.random()
        if action < subs_prob: #substitution
            query.append(random.choice([n for n in NUCS if n != nuc]))
            # print("substituting ", nuc, " with ", query[-1])
            db_pos += 1
        elif action < subs_prob + del_prob: #deletion
            db_pos += 1
            # print("deleting ", nuc)
        elif action < subs_prob + del_prob + ins_prob: #insertion
            query.append(random.choice(NUCS))
            # print("inserting ", query[-1])
        else:
            query.append(nuc)
            db_pos += 1

    return query, db_pos

def analyze(results, start, end):
    # analyzes the results of an alignment to determine if the exact answer was found, if it was the first result, 
    # the maximum overlap with the correct answer, and the overlap of the first result with the correct answer

    exact_found = exact_first = False
    max_overlap = first_overlap = float('-inf')

    for i, algmt in enumerate(results['alignments']):
        overlap_start = max(start, algmt['start'])
        overlap_end = min(end, algmt['end'])
        overlap_length = max(overlap_end - overlap_start, 0)
        total_length = max(end, algmt['end']) - min(start, algmt['start'])
        overlap_proportion = overlap_length / total_length
        
        if overlap_proportion > max_overlap:
            max_overlap = overlap_proportion

        if algmt['start'] == start and algmt['end'] == end:
            exact_found = True

        if i == 0:
            first_overlap = overlap_proportion
            exact_first = exact_found

    return exact_found, exact_first, max_overlap, first_overlap

def analyze_exact(results, start):
    # analyzes the results of an alignment to determine if the exact answer was found and if it was the first 
    
    starts = [algmt['start'] for algmt in results['alignments']]
    exact_found = start in starts
    exact_first = starts[0] == start
    return exact_found, exact_first

def test_alg(db, alignment_params, query_params, num_tests=100, query_lengths=[100, 200], full_analysis=True):
    # tests the alignment algorithm by generating queries of length query_lengths from the database and running the algorithm on them
    # num_tests is the number of tests run for each query length
    # if full_analysis is False it will only check for exact matches with the solution rather than computing the overlap
    # see the readme for an explanation of the return value

    eps, gap_open, gap_extend, min_nuc_score, min_ungapped_score = alignment_params

    extender = gap_extension.GapExtender.from_files(conf_path, seq_path, epsilon=eps)

    index = gap_extension.load_seed_index('../seed.txt')

    # the columns of the table that will be returned
    time_medians = []
    time_means = []
    nonempty_results_percents = []
    num_results_agg = []
    exact_found_percents = []
    exact_first_percents = []
    max_overlap_avgs = []
    first_overlap_avgs = []
    first_score_medians = []
    first_score_mins = []

    for test_length in query_lengths:
        times = []
        nonempty_results = 0
        num_results = []
        max_overlaps= []
        first_overlaps = []
        exact_found = 0
        exact_first = 0
        first_scores = []
        for i in range(num_tests):
            # generate a random query
            start = random.randint(0, db.shape[0] - test_length)
            raw_query, end = generate_query(db, start, test_length, query_params)
            query = ''.join(raw_query)

            # find the seeds
            seed_hits = gap_extension.find_seed_hits(query, index)

            # run the algorithm
            start_time = time.time()
            results = extender.align(query, seed_hits, gap_open=gap_open, gap_extend=gap_extend, min_nuc_score=min_nuc_score, min_ungapped_score=min_ungapped_score)
            times.append(time.time() - start_time)
            # print(f'length: {test_length}, start: {start}, results: {results}')
            if results['status'] == 'OK': # an alignment was found
                nonempty_results += 1
                num_results.append(len(results['alignments']))
                first_scores.append(results['alignments'][0]['score'])
                if full_analysis:
                    analysis = analyze(results, start, end)
                    exact_found += int(analysis[0])
                    exact_first += int(analysis[1])
                    max_overlaps.append(analysis[2])
                    first_overlaps.append(analysis[3])
                else:
                    analysis = analyze_exact(results, start)
                    exact_found += int(analysis[0])
                    exact_first += int(analysis[1])
            else:
                num_results.append(0)
        time_medians.append(statistics.median(times))
        time_means.append(statistics.mean(times))
        nonempty_results_percents.append(nonempty_results/num_tests)
        num_results_agg.append(num_results if num_tests <= 20 else statistics.median(num_results))
        exact_found_percents.append(exact_found/num_tests)
        exact_first_percents.append(exact_first/num_tests)
        max_overlap_avgs.append(statistics.mean(max_overlaps) if max_overlaps else -1)
        first_overlap_avgs.append(statistics.mean(first_overlaps) if first_overlaps else -1)
        first_score_medians.append(statistics.median(first_scores))
        first_score_mins.append(min(first_scores))

    return pd.DataFrame({'Median run time': time_medians,
                         'Mean run time': time_means,
                         'Nonempty results percent': nonempty_results_percents, 
                         'Number of results (list or median)': num_results_agg,
                         'Exact answer found percent': exact_found_percents, 
                         'Exact answer first percent': exact_first_percents, 
                         'Avg max overlap avg': max_overlap_avgs, 
                         'Avg first overlap': first_overlap_avgs,
                         'Median first score': first_score_medians, 
                         'Minimum first score': first_score_mins},
                        index=query_lengths)