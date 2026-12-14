#Index builder part 2!
# This time we have them output each seed followed by potential indices
# Inputs are the sequence file, their proabilities, epsilon, seed length, and threshold
import sys
import math
import numpy as np
import pandas as pd
from collections import defaultdict

NUCS = "ACGT"

def build_database(confidence_path, seq_path):
    confidence = np.loadtxt(confidence_path)
    with open(seq_path, encoding="utf-8") as file:
        seq_str = "".join(file.read().split()).upper()
    seq = np.array(list(seq_str))
    if len(confidence) != len(seq):
        raise ValueError("Confidence values and sequence must have the same length")
    length = len(seq)

    cols_dict = {}
    for nuc in NUCS:
        probs = np.empty(length)
        nuc_predicted = (seq == nuc)
        probs[nuc_predicted] = confidence[nuc_predicted]
        probs[~nuc_predicted] = (1 - confidence[~nuc_predicted]) / 3
        cols_dict[nuc] = probs

    return pd.DataFrame(cols_dict), seq_str

def log_prob_matrix(db, epsilon):
    """our log function, takes prob p and epsilon and returns the log of r/0.25 exept matrix version"""
    raw_probs = db[list(NUCS)].to_numpy()
    adjusted_probs = (1.0 - epsilon) * raw_probs + (epsilon / 3.0) * (1.0 - raw_probs)
    return np.log(adjusted_probs)

def variants_for_window(log_probs, start, k, log_threshold):
    """All k-mers at this window whose probability >= exp(log_threshold)."""
    opts = [] # Array with the sorted probs of 4 integers at each position
    for j in range(k):
        row = log_probs[start + j]
        opts.append(sorted(((row[a], a) for a in range(4)), reverse=True))

    suffix_best = [0.0] * (k + 1) #Gives us best possible score at each position, needed for DFS
    for j in range(k - 1, -1, -1): #so like, if youre at this position, the best thing that can be added to your current score given the rest is stored here :)
        suffix_best[j] = suffix_best[j + 1] + opts[j][0][0] # [-1.0, -0.8, -0.4, -0.2, -0.0]

    out = [] #valid k-mers w/ scores
    word = [None] * k #nucleotide choices as DFS builds k-mer

    def dfs(j, score):
        if score + suffix_best[j] < log_threshold: #if new nt makes it impossible to get above thresh, return
            return
        if j == k: #checks of kmer done
            out.append(("".join(word), score))
            return
        for s, a in opts[j]:
            if score + s + suffix_best[j + 1] < log_threshold: #if new kmer with new letter is below thresh for this index, don't recurse
                break
            word[j] = NUCS[a]
            dfs(j + 1, score + s) #recurse

    dfs(0, 0.0)
    return out

def build_index(db, seq, epsilon, k, threshold):
    log_probs = log_prob_matrix(db, epsilon)
    log_threshold = math.log(threshold)
    index = defaultdict(list)
    for start in range(len(seq) - k + 1):
        if any(c not in NUCS for c in seq[start:start + k]):
            continue
        for word, score in variants_for_window(log_probs, start, k, log_threshold):
            index[word].append((start, math.exp(score)))
    return index

def write_index(index, out_path):
    """One line per k-mer 'AAAA: pos, pos, pos'."""
    with open(out_path, "w") as f:
        for word in sorted(index):
            positions = sorted(pos for pos, _ in index[word])
            f.write(f"{word} {' '.join(map(str, positions))};")

def main():
    if sys.argv[1:2] == ["sweep"]:
        seq_path, prob_path, epsilon = sys.argv[2], sys.argv[3], float(sys.argv[4])
        db, seq = build_database(prob_path, seq_path)
        run_sweep(db, seq, epsilon)
        return

    if len(sys.argv) != 6:
        print("Usage:\npython indexBuilder.py seq.txt confidence.txt "
              "epsilon index-size threshold")
        sys.exit(1)
    seq_path, prob_path = sys.argv[1], sys.argv[2]
    epsilon, k, threshold = float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])

    db, seq = build_database(prob_path, seq_path)
    index = build_index(db, seq, epsilon, k, threshold)
    write_index(index, "seed.txt")
    n_hits = sum(len(v) for v in index.values())
    print(f"Indexed {len(index)} distinct {k}-mers ({n_hits} entries) "
          f"from {len(seq)} bases -> seed.txt")

def window_stats(log_probs, start, k, log_threshold, max_variants):
    """Count variants and sum their probability for one window, storing nothing."""
    window = log_probs[start:start + k]
    order = np.argsort(-window, axis=1)
    scores = np.take_along_axis(window, order, axis=1)
    best_remaining = np.append(np.cumsum(scores[::-1, 0])[::-1], 0.0)
    if best_remaining[0] < log_threshold:
        return 0, 0.0, False
    scores = scores.tolist()
    best_remaining = best_remaining.tolist()

    count, mass, truncated = 0, 0.0, False

    def dfs(offset, score):
        nonlocal count, mass, truncated
        if truncated:
            return
        if offset == k:
            count += 1
            mass += math.exp(score)
            if count >= max_variants:
                truncated = True
            return
        for s in scores[offset]:                      # already sorted best -> worst
            if score + s + best_remaining[offset + 1] < log_threshold:
                break
            dfs(offset + 1, score + s)

    dfs(0, 0.0)
    return count, mass, truncated


def evaluate(log_probs, valid_starts, n_total_windows, k, threshold,
             n_sample=3000, max_variants=100_000, seed=0):
    rng = np.random.default_rng(seed)
    starts = valid_starts[valid_starts <= len(log_probs) - k]
    sample = rng.choice(starts, size=min(n_sample, len(starts)), replace=False)
    log_threshold = math.log(threshold)

    counts = np.zeros(len(sample))
    masses = np.zeros(len(sample))
    n_truncated = 0
    for i, start in enumerate(sample):
        counts[i], masses[i], was_truncated = window_stats(
            log_probs, int(start), k, log_threshold, max_variants)
        n_truncated += was_truncated

    entries_est = counts.mean() * n_total_windows
    return {
        "k": k, "threshold": threshold,
        "empty_windows": (counts == 0).mean(),
        "mean_coverage": masses.mean(),
        "p10_coverage": np.percentile(masses, 10),
        "mean_variants": counts.mean(),
        "max_variants": counts.max(),
        "truncated": n_truncated / len(sample),
        "entries_est": int(entries_est),
        "chance_hits_per_query": entries_est / 4**k,
    }


def run_sweep(db, seq, epsilon, ks=(8, 10, 12, 14, 16), ts=(0.9, 0.8, 0.7)):
    log_probs = log_prob_matrix(db, epsilon)
    # a window start is valid if none of its k bases are non-ACGT
    bad = np.array([c not in NUCS for c in seq], dtype=int)
    bad_cum = np.concatenate([[0], np.cumsum(bad)])
    rows = []
    for k in ks:
        n_windows = len(seq) - k + 1
        starts = np.arange(n_windows)
        valid = starts[(bad_cum[starts + k] - bad_cum[starts]) == 0]
        for t in ts:                                   # t = min avg prob per base
            row = evaluate(log_probs, valid, n_windows, k, t ** k)
            rows.append(row)
            print(row, flush=True)
    print(pd.DataFrame(rows).to_string())

if __name__ == "__main__":
    main()
