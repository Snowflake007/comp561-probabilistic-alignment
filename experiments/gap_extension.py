from itertools import groupby
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from experiments.helpers import build_database

BASES = "ACGT"
BASE_INDEX = {base: i for i, base in enumerate(BASES)}
MATCH, INSERT, DELETE = range(3)


def _encode(sequence):
    try:
        return np.fromiter(
            (BASE_INDEX[base] for base in sequence.upper()), dtype=np.intp
        )
    except KeyError as exc:
        raise ValueError(f"Expected A/C/G/T, found {exc.args[0]!r}") from exc

def _ungapped_flank_score(query, scores, x_drop):
    running = best = 0.0
    for base, position_scores in zip(query, scores):
        running += float(position_scores[base])
        best = max(best, running)
        if best - running >= x_drop:
            break
    return best

def _extend_flank(query, target, scores, gap_open, gap_extend):
    """Find the highest-scoring prefixes starting at the seed boundary."""
    shape = (len(query) + 1, len(target) + 1, 3)
    dp = np.full(shape, -np.inf)
    previous = np.full(shape, -1, dtype=np.int8)
    dp[0, 0, MATCH] = 0.0

    for i in range(shape[0]):
        for j in range(shape[1]):
            if i and j:
                diagonal = dp[i - 1, j - 1]
                state = int(diagonal.argmax())
                dp[i, j, MATCH] = diagonal[state] + scores[j - 1, query[i - 1]]
                previous[i, j, MATCH] = state

            if i:
                opened = dp[i - 1, j, MATCH] - gap_open
                extended = dp[i - 1, j, INSERT] - gap_extend
                if opened >= extended:
                    dp[i, j, INSERT] = opened
                    previous[i, j, INSERT] = MATCH
                else:
                    dp[i, j, INSERT] = extended
                    previous[i, j, INSERT] = INSERT

            if j:
                opened = dp[i, j - 1, MATCH] - gap_open
                extended = dp[i, j - 1, DELETE] - gap_extend
                if opened >= extended:
                    dp[i, j, DELETE] = opened
                    previous[i, j, DELETE] = MATCH
                else:
                    dp[i, j, DELETE] = extended
                    previous[i, j, DELETE] = DELETE

    i, j, state = map(int, np.unravel_index(dp.argmax(), dp.shape))
    score = float(dp[i, j, state])
    target_used = j
    operations = []

    while i or j:
        predecessor = int(previous[i, j, state])
        if state == MATCH:
            operations.append("=" if query[i - 1] == target[j - 1] else "X")
            i -= 1
            j -= 1
        elif state == INSERT:
            operations.append("I")
            i -= 1
        else:
            operations.append("D")
            j -= 1
        state = predecessor

    operations.reverse()
    return score, target_used, operations

def load_seed_index(filename):
    index = {}
    seed_length = None

    with open(filename, encoding="utf-8") as file:
        for record in file.read().split(";"):
            fields = record.split()
            if not fields:
                continue
            seed = fields[0].upper()

            if any(base not in "ACGT" for base in seed):
                raise ValueError(f"Invalid seed: {seed}")
            if seed_length is None:
                seed_length = len(seed)
            elif len(seed) != seed_length:
                raise ValueError("All seeds must have the same length")

            positions = [int(value) for value in fields[1:]]
            if any(position < 0 for position in positions):
                raise ValueError("Target positions must be nonnegative")
            index.setdefault(seed, []).extend(positions)
    return index

def find_seed_hits(query, index):
    if not index:
        return []

    query = query.upper()
    seed_length = len(next(iter(index)))
    hits = []
    for query_start in range(len(query) - seed_length + 1):
        seed = query[query_start:query_start + seed_length]

        for target_start in index.get(seed, []):
            hits.append((query_start, target_start, seed_length))

    return hits

class GapExtender:
    def __init__(self, database, target_sequence, *, epsilon):
        self._target = _encode(target_sequence)
        probabilities = database.loc[:, list(BASES)].to_numpy(dtype=float)
        if len(probabilities) != len(self._target):
            raise ValueError("The database and target must have the same length")
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0)
        ):
            raise ValueError("Each target row must contain four valid probabilities")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        adjusted = (1 - epsilon) * probabilities + (epsilon / 3) * (1 - probabilities)
        with np.errstate(divide="ignore"):
            self._scores = np.log(adjusted / 0.25)

    @classmethod
    def from_files(cls, confidence_path, sequence_path, *, epsilon):
        raw_sequence = Path(sequence_path).read_text(encoding="utf-8")
        target_sequence = "".join(raw_sequence.split()).upper()
        if raw_sequence == target_sequence:
            database = build_database(confidence_path, sequence_path)
        else:
            with TemporaryDirectory() as directory:
                normalized_path = Path(directory) / "target.txt"
                normalized_path.write_text(target_sequence, encoding="utf-8")
                database = build_database(confidence_path, normalized_path)

        return cls(database, target_sequence, epsilon=epsilon)

    def align(
            self,
            query,
            seed_hits,
            *,
            gap_open,
            gap_extend,
            flank_size,
            min_score=0.0,
            ungapped_x_drop=5.0,
            min_ungapped_score=0.0,
    ):
        if not isinstance(flank_size, Integral) or flank_size < 0:
            raise ValueError("flank_size must be a nonnegative integer")
        if not all(np.isfinite(cost) and cost > 0 for cost in (gap_open, gap_extend)):
            raise ValueError("Gap costs must be finite and positive")
        if not np.isfinite(min_score):
            raise ValueError("min_score must be finite")

        query = _encode(query)
        alignments = {}
        seen_hits = set()

        for query_start, target_start, seed_length in seed_hits:
            hit = (query_start, target_start, seed_length)
            if not all(isinstance(value, Integral) for value in hit):
                raise ValueError("Seed starts and seed length must be integers")
            query_start, target_start, seed_length = map(int, hit)
            query_end = query_start + seed_length
            target_end = target_start + seed_length
            if (
                    seed_length <= 0
                    or query_start < 0 or query_end > len(query)
                    or target_start < 0 or target_end > len(self._target)
            ):
                raise ValueError(f"Seed hit is outside the query or target: {hit}")
            if hit in seen_hits:
                continue
            seen_hits.add(hit)

            query_seed = query[query_start:query_end]
            target_seed = self._target[target_start:target_end]
            seed_scores = self._scores[np.arange(target_start, target_end), query_seed]
            seed_score = float(seed_scores.sum())
            if not np.isfinite(seed_score):
                continue

            query_left = max(0, query_start - flank_size)
            target_left = max(0, target_start - flank_size)
            right_stop = target_end + flank_size

            left_query = query[query_left:query_start][::-1]
            left_scores = self._scores[target_left:target_start][::-1]
            right_query = query[query_end:query_end + flank_size]
            right_scores = self._scores[target_end:right_stop]

            ungapped_score = (
                    seed_score
                    + _ungapped_flank_score(left_query, left_scores, ungapped_x_drop)
                    + _ungapped_flank_score(right_query, right_scores, ungapped_x_drop)
            )
            if ungapped_score < min_ungapped_score:
                continue

            left_score, left_used, left_ops = _extend_flank(
                left_query,
                self._target[target_left:target_start][::-1],
                left_scores,
                gap_open,
                gap_extend,
            )
            right_score, right_used, right_ops = _extend_flank(
                right_query,
                self._target[target_end:right_stop],
                right_scores,
                gap_open,
                gap_extend,
            )

            score = left_score + seed_score + right_score
            if score <= min_score:
                continue
            if not np.isfinite(ungapped_x_drop) or ungapped_x_drop <= 0:
                raise ValueError("ungapped_x_drop must be finite and positive")
            if not np.isfinite(min_ungapped_score):
                raise ValueError("min_ungapped_score must be finite")

            seed_ops = ["=" if q == t else "X" for q, t in zip(query_seed, target_seed)]
            operations = left_ops[::-1] + seed_ops + right_ops
            cigar = "".join(
                f"{sum(1 for _ in run)}{operation}"
                for operation, run in groupby(operations)
            )
            start = target_start - left_used
            end = target_end + right_used
            key = (start, end, cigar)
            existing = alignments.get(key)
            if existing is None or score > existing["score"]:
                alignments[key] = {
                    "start": start, "end": end, "score": score, "cigar": cigar
                }

        ranked = sorted(
            alignments.values(),
            key=lambda item: (-item["score"], item["start"], item["end"], item["cigar"]),
        )
        return {"status": "OK" if ranked else "NO ALIGNMENT FOUND", "alignments": ranked}
