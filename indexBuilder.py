#Creepy and wet index builder
#Outputs a file with the index, index prob, and index location.
# Inputs are index size, reference database, and db probability
# Also need to specify epsilon
# r=(1-epsilon)p (probability that the nucleotide x is at this position)+epsilon/3(1-p)
# indexBuilder.py seq.txt confidence.txt epsilon

import sys
import math
from collections import defaultdict


def load_inputs(seq_path, prob_path):
    """read those inputs and store em as lists."""
    with open(seq_path) as f:
        seq = "".join(f.read().split()).upper()   # strip all whitespace
    with open(prob_path) as f:
        probs = [float(x) for x in f.read().split()]
    return seq, probs

def base_log_prob(p, epsilon):
    """our log function, takes prob p and epsilon and returns the log of r/0.25"""
    r = (1.0 - epsilon) * p + (epsilon / 3.0) * (1.0 - p)
    return math.log(4*r)

def build_index(seq, probs, epsilon, k):
    """
    Returns {kmer_string: [(start_position, window_probability)]}.
    """
    # do calc for each
    log_r = [base_log_prob(p, epsilon) for p in probs]

    index = defaultdict(list)
    log_p_window = 0.0

    for i in range(len(seq)):
        log_p_window += log_r[i]
        if i >= k:
            log_p_window -= log_r[i - k]
        if i >= k - 1:
            word = seq[i - k + 1 : i + 1]
            index[word].append((i - k + 1, math.exp(log_p_window)))

    return index

def build_evildex(seq, probs, epsilon, k):
    """
    Returns list[low-prob mer]
    """
    evildex = [base_log_prob((1-p)/3, epsilon) for p in probs]

    return evildex
def write_index(index, out_path):
    """Output file: kmer, window probability, location (one hit per line)."""
    with open(out_path, "w") as f:
        for word, hits in index.items():
            for pos, prob in hits:
                f.write(f"{word}\t{prob:.6g}\t{pos}\n")

def main():
    if len(sys.argv) != 5:
        print("Usage:")
        print("python indexBuilder.py seq.txt confidence.txt epsilon index-size")
        sys.exit(1)

    seq_path = sys.argv[1]
    prob_path = sys.argv[2]
    epsilon = float(sys.argv[3])
    k = int(sys.argv[4])

    seq, probs = load_inputs(seq_path, prob_path)
    index = build_index(seq, probs, epsilon, k)
    write_index(index, "index.txt")
    print(f"Indexed {len(index)} distinct {k}-mers from {len(seq)} bases "
          f"-> index.txt")

if __name__ == "__main__":
    main()
