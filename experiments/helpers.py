import  numpy as np
import pandas as pd

CONF_FILENAME = 'portion_chr22_predicted_BoreoEutherian_ancestor_confidence.txt'
SEQ_FILENAME = 'portion_chr22_predicted_BoreoEutherian_ancestor_seq.txt'

def read_files(confidence_path, seq_path):
    confidence = np.loadtxt(confidence_path)
    with open(seq_path, encoding="utf-8") as file:
        seq = np.array(list(file.read()))
    if len(confidence) != len(seq):
        raise ValueError("Confidence values and sequence must have the same length")
    return confidence, seq

def build_database(confidence_path, seq_path):
    confidence, seq = read_files(confidence_path, seq_path)
    length = len(seq) 

    cols_dict = {}
    for nuc in 'ACGT':
        probs = np.empty(length)
        nuc_predicted = (seq == nuc)
        probs[nuc_predicted] = confidence[nuc_predicted]
        probs[~nuc_predicted] = (1 - confidence[~nuc_predicted]) / 3
        cols_dict[nuc] = probs
    
    return pd.DataFrame(cols_dict)
