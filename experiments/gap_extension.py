from itertools import groupby
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from helpers import build_database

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
    # The running score can go negative. We return the best prefix score,
    # with the empty prefix worth 0, so a flank can contribute nothing.
    running = best = 0.0
    for base, position_scores in zip(query, scores):
        running += float(position_scores[base])
        best = max(best, running)
        if best - running >= x_drop:
            break
    return best

def _extend_flank(query, target, scores, gap_open, gap_extend, x_drop, *, max_extra_target_bases=50,):
    """Align the whole query flank within a bounded target flank.
    The target flank may be up to max_extra_target_bases longer than the query flank. This allows deletions while bounding the search.
    Both the X-drop attempt and the unpruned retry use this limit.
    Alignments requiring a larger target span can be missed.
    """
    target_limit = len(query) + max_extra_target_bases
    target = target[:target_limit]
    scores = scores[:target_limit]
    result = _run_flank_dp(
        query, target, scores, gap_open, gap_extend, x_drop
    )
    if result is None:
        # X-drop may discard every path that consumes the whole query.
        # Retry without score pruning, but keep the same target limit.
        result = _run_flank_dp(
            query, target, scores, gap_open, gap_extend, np.inf
        )
    return result

def _run_flank_dp(query, target, scores, gap_open, gap_extend, x_drop):
    query_length = len(query)
    if query_length == 0:
        return 0.0, 0, []

    origin = (0, 0, MATCH)
    # Each key is (query bases consumed, target bases consumed, end state).
    # A gap advances i+j by one and a paired column advances it by two.

    # A state is (i, j, last_operation), where i and j count the query and target bases consumed. We process states in order of i + j.
    # Gaps advance by one and go into 'following'. A match or mismatch advances by two and goes into 'diagonal'.
    current = {origin: (0.0, None)}
    following = {}
    parents = {}
    best_score = 0.0
    full_score = -np.inf
    full_endpoint = None

    while current or following:
        if current:
            endpoint = max(current, key=lambda cell: current[cell][0])
            if current[endpoint][0] > best_score:
                best_score = current[endpoint][0]

        diagonal = {}
        cutoff = best_score - x_drop
        for cell, (score, predecessor) in current.items():
            if not np.isfinite(score) or score < cutoff:
                continue
            parents[cell] = predecessor
            i, j, state = cell
            if i == query_length:
                # A valid endpoint consumes the whole query flank. The target can
                # end at any j, so keep the highest-scoring endpoint that survives.
                if score > full_score:
                    full_score = score
                    full_endpoint = cell
                # With the query exhausted, a further deletion only lowers the score.
                continue

            if j < len(target):
                paired = (i + 1, j + 1, MATCH)
                paired_score = score + float(scores[j, query[i]])
                _keep_best(diagonal, paired, paired_score, cell)

            # Insertion consumes a query base. Deletion consumes a target base.
            # Continuing the same gap costs gap_extend. Starting one costs gap_open. Switching directly between the two gap types is disallowed.
            if state != DELETE:
                penalty = gap_extend if state == INSERT else gap_open
                _keep_best(following, (i + 1, j, INSERT), score - penalty, cell)

            if j < len(target) and state != INSERT:
                penalty = gap_extend if state == DELETE else gap_open
                _keep_best(following, (i, j + 1, DELETE), score - penalty, cell)

        current, following = following, diagonal

    if full_endpoint is None:
        return None

    operations = []
    cell = full_endpoint
    while cell != origin:
        i, j, state = cell
        if state == MATCH:
            operations.append("=" if query[i - 1] == target[j - 1] else "X")
        elif state == INSERT:
            operations.append("I")
        else:
            operations.append("D")
        cell = parents[cell]

    operations.reverse()
    return full_score, full_endpoint[1], operations


def _keep_best(frontier, cell, score, predecessor):
    existing = frontier.get(cell)
    if existing is None or score > existing[0]:
        frontier[cell] = (score, predecessor)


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

    """Build the database from the input files and pass it to the regular constructor."""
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
            min_nuc_score=0.0,
            ungapped_x_drop=5.0,
            gapped_x_drop=10.0,
            min_ungapped_score=0.0,
            max_extra_target_bases=50,
    ):
        """Align the entire query through each qualifying seed in the target."""
        if not all(np.isfinite(cost) and cost > 0 for cost in (gap_open, gap_extend)):
            raise ValueError("Gap costs must be finite and positive")
        if not np.isfinite(min_nuc_score):
            raise ValueError("min_nuc_score must be finite")

        for name, value in (
            ("ungapped_x_drop", ungapped_x_drop),
            ("gapped_x_drop", gapped_x_drop),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(min_ungapped_score):
            raise ValueError("min_ungapped_score must be finite")
        if (
                isinstance(max_extra_target_bases, bool)
                or not isinstance(max_extra_target_bases, Integral)
                or max_extra_target_bases < 0
        ):
            raise ValueError("max_extra_target_bases must be a nonnegative integer")

        # calculate the overall min score based on the minimum average per-nucleiotide score
        min_score = min_nuc_score * len(query)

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

            # Reverse the left flank so both extensions move outward from the seed using the same algorithm.
            # Reverse the left operations again when assembling the CIGAR in target order.
            left_query = query[:query_start][::-1]
            left_scores = self._scores[:target_start][::-1]
            right_query = query[query_end:]
            right_scores = self._scores[target_end:]

            ungapped_score = (
                    seed_score
                    + _ungapped_flank_score(left_query, left_scores, ungapped_x_drop)
                    + _ungapped_flank_score(right_query, right_scores, ungapped_x_drop)
            )
            if ungapped_score < min_ungapped_score:
                continue

            # The ungapped score screens the seed.
            # Gapped extension starts again from the seed and chooses its own path on each side.
            left = _extend_flank(
                left_query,
                self._target[:target_start][::-1],
                left_scores,
                gap_open,
                gap_extend,
                gapped_x_drop,
                max_extra_target_bases=max_extra_target_bases,
            )
            if left is None:
                continue
            right = _extend_flank(
                right_query,
                self._target[target_end:],
                right_scores,
                gap_open,
                gap_extend,
                gapped_x_drop,
                max_extra_target_bases=max_extra_target_bases,
            )

            if right is None:
                continue

            left_score, left_used, left_ops = left
            right_score, right_used, right_ops = right
            score = left_score + seed_score + right_score

            # This cutoff filters reported alignments after both flank searches and their tracebacks have finished.
            if score <= min_score:
                continue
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
