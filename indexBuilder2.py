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
    q = db[list(NUCS)].to_numpy()
    r = (1.0 - epsilon) * q + (epsilon / 3.0) * (1.0 - q)
    return np.log(r)

def variants_for_window(L, start, k, log_threshold):
    """All k-mers at this window whose probability >= exp(log_threshold)."""
    opts = [] # Array with the sorted probs of 4 integers at each position
    for j in range(k):
        row = L[start + j]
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
    L = log_prob_matrix(db, epsilon)
    log_threshold = math.log(threshold)
    index = defaultdict(list)
    for start in range(len(seq) - k + 1):
        if any(c not in NUCS for c in seq[start:start + k]):
            continue
        for word, score in variants_for_window(L, start, k, log_threshold):
            index[word].append((start, math.exp(score)))
    return index

def write_index(index, out_path):
    """One line per k-mer: 'AAAA: pos, pos, pos'."""
    with open(out_path, "w") as f:
        for word in sorted(index):
            positions = sorted(pos for pos, _ in index[word])
            f.write(f"{word}: {', '.join(map(str, positions))}\n")

def main():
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

if __name__ == "__main__":
    main()
