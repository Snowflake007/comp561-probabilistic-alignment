import random
import pandas as pd
import statistics

NUCS = ['A', 'C', 'G', 'T']

subs_prop = 0.3
del_prop = 0.1
ins_prop = 0.1
# transition/transversion?

gap_open = 1
gap_extend = 0.3
seed_length = 10

def generate_dbsection(db, start, length):
    # generates a concrete (non-probabilistic) section of the db according to the probabilities
    # no substitutions or indels, this is a possible section of the db sequence, not a realistic query

    section = []
    for i in range(length):
        section.append(random.choices(NUCS, db.iloc[start + i])[0])

    return section


def generate_query(db, start, length):
    # generates a query from the database using the nucleotide probabilities and performing substitutions & indels

    query = []
    db_pos = start
    
    while len(query) < length:
        if db_pos >= db.shape[0]:
            print("Warning: returning shorter sequence due to reaching the end of the database")
            return query

        nuc = random.choices(NUCS, db.iloc[db_pos])[0]
        # print('\n query pos ', len(query), 'db pos ', db_pos, 'nuc ', nuc, end=' ')

        action = random.random()
        if action < subs_prop: #substitution
            query.append(random.choice([n for n in NUCS if n != nuc]))
            # print("substituting ", nuc, " with ", query[-1])
            db_pos += 1
        elif action < subs_prop + del_prop: #deletion
            db_pos += 1
            # print("deleting ", nuc)
        elif action < subs_prop + del_prop + ins_prop: #insertion
            query.append(random.choice(NUCS))
            # print("inserting ", query[-1])
        else:
            query.append(nuc)
            db_pos += 1

    return query



def compute_overlap_proportion(start1, end1, start2, end2):
    overlap_start = max(start1, start2)
    overlap_end = min(end1, end2)
    overlap_length = max(overlap_end - overlap_start, 0)
    total_length = max(end1, end2) - min(start1, start2)
    return overlap_length / total_length

def analyze(results, start, test_length):
    answer_found = False
    max_overlap = float('-inf')
    for algmt in results['alignments']:
        overlap_start = max(start, algmt['start'])
        overlap_end = min(start + test_length, algmt['end'])
        overlap_proportion = max(overlap_end - overlap_start, 0) / test_length
        if overlap_proportion > max_overlap:
            max_overlap = overlap_proportion

        if algmt['start'] == start:
            answer_found = True

    first_overlap = max(min(start + test_length, results['alignments'][0]['end']) - max(start, results['alignments'][0]['start']), 0) / test_length
    answer_first = results['alignments'][0]['start'] == start

    return answer_found, answer_first, max_overlap, first_overlap

def analyze_exact(results, start):
    starts = [algmt['start'] for algmt in results['alignments']]
    answer_found = start in starts
    answer_first = starts[0] == start
    return answer_found, answer_first

def test_alg(db, extender, num_tests=100, query_lengths=[100, 200], full_analysis=True):    
    nonempty_results_percents = []
    exact_found_percents = []
    exact_first_percents = []
    max_overlap_avgs = []
    first_overlap_avgs = []
    for test_length in query_lengths:
        nonempty_results = 0
        max_overlaps= []
        first_overlaps = []
        answer_found = 0
        answer_first = 0
        for i in range(num_tests):
            start = random.randint(0, db.shape[0] - test_length)
            query = generate_query(db, start, test_length)
            seed_hits = [(10, start + 10, seed_length)]
            results = extender.align(''.join(query), seed_hits, gap_open=gap_open, gap_extend=gap_extend)
            print(f'length: {test_length}, start: {start}, results: {results}')
            if results['status'] == 'OK':
                nonempty_results += 1
                if full_analysis:
                    analysis = analyze(results, start, test_length)
                    answer_found += int(analysis[0])
                    answer_first += int(analysis[1])
                    max_overlaps.append(analysis[2])
                    first_overlaps.append(analysis[3])
                else:
                    analysis = analyze_exact(results, start)
                    answer_found += int(analysis[0])
                    answer_first += int(analysis[1])
        print(max_overlaps)
        nonempty_results_percents.append(nonempty_results/num_tests)
        exact_found_percents.append(answer_found/num_tests)
        exact_first_percents.append(answer_first/num_tests)
        max_overlap_avgs.append(statistics.mean(max_overlaps) if max_overlaps else -1)
        first_overlap_avgs.append(statistics.mean(first_overlaps) if first_overlaps else -1)
        print(max_overlap_avgs)

    return pd.DataFrame({'Nonempty results percent': nonempty_results_percents, 
                         'Exact answer found percent': exact_found_percents, 
                         'Exact answer first percent': exact_first_percents, 
                         'Max overlap avg': max_overlap_avgs, 
                         'First overlap avg': first_overlap_avgs}, 
                        index=query_lengths)