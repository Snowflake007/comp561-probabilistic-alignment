from math import log
import pytest
import numpy as np
from experiments import gap_extension as gap_module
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
        query, [seed], gap_open=GAP_OPEN, gap_extend=GAP_EXTEND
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
        gap_open=GAP_OPEN, gap_extend=GAP_EXTEND,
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
        gap_open=GAP_OPEN, gap_extend=GAP_EXTEND,
    )

    assert result["status"] == "OK"
    assert len(result["alignments"]) == 1
    assert result["alignments"][0]["cigar"] == "8="

def test_empty_seed_list(tmp_path):
    extender = make_extender(tmp_path, "AACCGGTT")

    result = extender.align(
        "AACCGGTT", [],
        gap_open=GAP_OPEN, gap_extend=GAP_EXTEND,
    )

    assert result == {"status": "NO ALIGNMENT FOUND", "alignments": []}
@pytest.mark.parametrize(
    "min_ungapped_score, expected_status",
    [
        (7.5, "OK"),
        (12.0, "NO ALIGNMENT FOUND"),
    ],
    ids=["both-flanks-pass-cutoff", "hit-below-cutoff"],
)
def test_ungapped_extension_score_controls_gapped_pass(
    tmp_path, min_ungapped_score, expected_status,
):
    target = "AACCGGTT"
    extender = make_extender(tmp_path, target)

    # The seed covers two bases, with three more matches on each side.
    # Reaching 7.5 requires contributions from both flanks.
    result = extender.align(
        target,
        [(3, 3, 2)],
        gap_open=GAP_OPEN,
        gap_extend=GAP_EXTEND,
        min_ungapped_score=min_ungapped_score,
    )

    assert result["status"] == expected_status
    if expected_status == "OK":
        assert [hit["cigar"] for hit in result["alignments"]] == ["8="]
    else:
        assert result["alignments"] == []


@pytest.mark.parametrize(
    "x_drop, expected_status",
    [
        (3.0, "NO ALIGNMENT FOUND"),
        (4.0, "OK"),
    ],
    ids=["stops-at-mismatch", "recovers-after-mismatch"],
)
def test_ungapped_x_drop_controls_extension_past_mismatch(
    tmp_path, x_drop, expected_status,
):
    extender = make_extender(tmp_path, "AAAACCCC")

    # The first base after the seed is a mismatch worth about -3.63.
    # X-drop 3 stops there. X-drop 4 lets the later matches recover.
    result = extender.align(
        "AATACCCC",
        [(0, 0, 2)],
        gap_open=GAP_OPEN,
        gap_extend=GAP_EXTEND,
        ungapped_x_drop=x_drop,
        min_ungapped_score=5.0,
    )

    assert result["status"] == expected_status
    assert bool(result["alignments"]) == (expected_status == "OK")


@pytest.mark.parametrize(
    "x_drop, expected_cigar, expected_end, expected_score",
    [
        (0.9, "4=2I4=", 8, 8 * exact_match_score() - 1.3),
        (2.0, "4=2I4=", 8, 8 * exact_match_score() - 1.3),
    ],
    ids=["retries-without-pruning", "keeps-gap-with-x-drop"],
)
def test_gapped_x_drop_preserves_full_query(
    tmp_path, x_drop, expected_cigar, expected_end, expected_score,
):
    extender = make_extender(tmp_path, "AACCGGTT")
    result = extender.align(
        "AACCAAGGTT",
        [(0, 0, 2)],
        gap_open=GAP_OPEN,
        gap_extend=GAP_EXTEND,
        gapped_x_drop=x_drop,
    )

    assert result == {
        "status": "OK",
        "alignments": [{
            "start": 0,
            "end": expected_end,
            "score": pytest.approx(expected_score),
            "cigar": expected_cigar,
        }],
    }


@pytest.mark.parametrize("x_drop", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_gapped_x_drop_is_rejected(tmp_path, x_drop):
    extender = make_extender(tmp_path, "AACCGGTT")

    with pytest.raises(ValueError, match="gapped_x_drop must be finite and positive"):
        extender.align(
            "AACCGGTT", [], gap_open=GAP_OPEN, gap_extend=GAP_EXTEND,
            gapped_x_drop=x_drop,
        )


def test_query_overhangs_are_consumed_as_insertions(tmp_path):
    extender = make_extender(tmp_path, "AACCGGTT")

    result = extender.align(
        "TAACCGGTTG",
        [(1, 0, 8)],
        gap_open=GAP_OPEN,
        gap_extend=GAP_EXTEND,
    )

    assert result == {
        "status": "OK",
        "alignments": [{
            "start": 0,
            "end": 8,
            "score": pytest.approx(8 * exact_match_score() - 2 * GAP_OPEN),
            "cigar": "1I8=1I",
        }],
    }


def test_negative_scoring_query_suffix_is_included(tmp_path):
    extender = make_extender(tmp_path, "TTTAACCGGTTCCC")

    result = extender.align(
        "AACCGGTTG",
        [(0, 3, 8)],
        gap_open=GAP_OPEN,
        gap_extend=GAP_EXTEND,
    )

    assert result == {
        "status": "OK",
        "alignments": [{
            "start": 3,
            "end": 11,
            "score": pytest.approx(8 * exact_match_score() - GAP_OPEN),
            "cigar": "8=1I",
        }],
    }
def test_unpruned_retry_keeps_target_limit(tmp_path, monkeypatch):
    extender = make_extender(tmp_path, "AACCGGTT" + "C" * 200)

    original = gap_module._run_flank_dp
    calls = []

    def recording_dp(query, target, scores, gap_open, gap_extend, x_drop):
        calls.append((len(query), len(target), x_drop))
        return original(
            query, target, scores, gap_open, gap_extend, x_drop
        )

    monkeypatch.setattr(gap_module, "_run_flank_dp", recording_dp)

    result = extender.align(
        "AACCAAGGTT",
        [(0, 0, 2)],
        gap_open=GAP_OPEN,
        gap_extend=GAP_EXTEND,
        gapped_x_drop=0.9,
        max_extra_target_bases=4,
    )

    assert any(np.isinf(x_drop) for _, _, x_drop in calls)

    for query_length, target_length, _ in calls:
        assert target_length <= query_length + 4

    best = result["alignments"][0]
    assert best["start"] == 0
    assert best["end"] == 8
    assert best["cigar"] == "4=2I4="
@pytest.mark.parametrize("allowance", [-1, 1.5, True])
def test_invalid_target_allowance_is_rejected(tmp_path, allowance):
    extender = make_extender(tmp_path, "AACCGGTT")

    with pytest.raises(ValueError, match="max_extra_target_bases"):
        extender.align(
            "AACCGGTT",
            [],
            gap_open=GAP_OPEN,
            gap_extend=GAP_EXTEND,
            max_extra_target_bases=allowance,
        )