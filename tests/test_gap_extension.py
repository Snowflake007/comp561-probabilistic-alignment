from math import log
import pytest
from experiments.gap_extension import GapExtender

EPSILON = 0.01
CONFIDENCE = 0.99
GAP_OPEN = 1.0
GAP_EXTEND = 0.3

def make_extender(tmp_path, target):
    sequence_path = tmp_path / "sequence.txt"
    confidence_path = tmp_path / "confidence.txt"

    sequence_path.write_text(target + "\n", encoding="utf-8")
    confidence_path.write_text(
        f"{CONFIDENCE}\n" * len(target), encoding="utf-8"
    )

    return GapExtender.from_files(
        confidence_path, sequence_path, epsilon=EPSILON
    )

def exact_match_score():
    # Seeing the predicted base can come from no mutation or from a
    # different ancestral base mutating into the predicted base.
    adjusted_probability = (
        (1 - EPSILON) * CONFIDENCE
        + (EPSILON / 3) * (1 - CONFIDENCE)
    )
    return log(adjusted_probability / 0.25)

@pytest.mark.parametrize(
    "target, query, seed, expected_start, expected_end, expected_cigar, gap_cost",
    [
        ("TAACCGGTTA", "AACCGGTT", (2, 3, 3), 1, 9, "8=", 0.0),
        ("AACCGGTT", "AACCAAGGTT", (6, 4, 2), 0, 8, "4=2I4=", 1.3),
        ("AACCAAGGTT", "AACCGGTT", (0, 0, 2), 0, 10, "4=2D4=", 1.3),
    ],
    ids=["extend-both-sides", "two-base-insertion", "two-base-deletion"],
)
def test_extension_and_affine_gap_score(
    tmp_path, target, query, seed, expected_start, expected_end,
    expected_cigar, gap_cost,
):
    extender = make_extender(tmp_path, target)

    result = extender.align(
        query, [seed], gap_open=GAP_OPEN, gap_extend=GAP_EXTEND, flank_size=20
    )

    assert result == {
        "status": "OK",
        "alignments": [
            {
                "start": expected_start,
                "end": expected_end,
                "score": pytest.approx(8 * exact_match_score() - gap_cost),
                "cigar": expected_cigar,
            }
        ],
    }

def test_seed_mismatch_uses_x_in_cigar(tmp_path):
    extender = make_extender(tmp_path, "AACC")

    result = extender.align(
        "AATC", [(0, 0, 4)],
        gap_open=GAP_OPEN, gap_extend=GAP_EXTEND, flank_size=0,
    )

    # At the mismatch position, the helper assigns this probability to T.
    ancestral_t = (1 - CONFIDENCE) / 3
    adjusted_t = (1 - EPSILON) * ancestral_t + (EPSILON / 3) * (1 - ancestral_t)
    expected_score = 3 * exact_match_score() + log(adjusted_t / 0.25)

    assert result == {
        "status": "OK",
        "alignments": [
            {
                "start": 0,
                "end": 4,
                "score": pytest.approx(expected_score),
                "cigar": "2=1X1=",
            }
        ],
    }

def test_two_different_seeds_produce_one_alignment(tmp_path):
    extender = make_extender(tmp_path, "AACCGGTT")

    result = extender.align(
        "AACCGGTT", [(0, 0, 2), (4, 4, 2)],
        gap_open=GAP_OPEN, gap_extend=GAP_EXTEND, flank_size=20,
    )

    assert result["status"] == "OK"
    assert len(result["alignments"]) == 1
    assert result["alignments"][0]["cigar"] == "8="

def test_empty_seed_list(tmp_path):
    extender = make_extender(tmp_path, "AACCGGTT")

    result = extender.align(
        "AACCGGTT", [],
        gap_open=GAP_OPEN, gap_extend=GAP_EXTEND, flank_size=20,
    )

    assert result == {"status": "NO ALIGNMENT FOUND", "alignments": []}