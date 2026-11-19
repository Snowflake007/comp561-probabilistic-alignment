# Alignment Algorithms for Probabilistic Sequences

COMP 561 — Fall 2026, Project 2

## Objective
Develop and evaluate an algorithm that aligns a short, non-probabilistic
DNA query against a long genome represented by nucleotide probabilities
at each position.

## Planned approach
- Define a probabilistic alignment score and gap model.
- Implement an exact dynamic-programming baseline for small inputs.
- Develop a seed-and-extend search method.
- Evaluate accuracy, runtime, and memory across different uncertainty
  levels, query lengths, and substitution/indel rates.

## Organization
- src/: implementation
- tests/: correctness tests and small synthetic examples
- experiments/: benchmark scripts and configurations
- results/: evaluation summaries and figures
- docs/: literature notes and methodology
- data/README.md: dataset source and preparation instructions

## Status
Literature review and algorithm design in progress.

## Team
- [Names]

## References
See docs/references.md.
