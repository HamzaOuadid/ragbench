import pytest

from ragbench.gate import check_regression, parse_fail_below


def test_parse_fail_below():
    assert parse_fail_below("-2pt") == -2.0
    assert parse_fail_below("-2.5pt") == -2.5
    assert parse_fail_below("0pt") == 0.0
    assert parse_fail_below(" -3pt ") == -3.0


def test_parse_fail_below_rejects_bad_format():
    with pytest.raises(ValueError):
        parse_fail_below("not-a-threshold")


def _fake_result(recall_at_5: float) -> dict:
    return {"retrievers": {"hybrid": {"recall_at_k": {"5": recall_at_5}, "mrr": 0.5}}}


def test_gate_passes_when_recall_improves():
    baseline = _fake_result(0.80)
    current = _fake_result(0.85)
    gate = check_regression(baseline, current, fail_below_pts=-2.0)
    assert gate.passed is True
    assert gate.delta_pts == pytest.approx(5.0)


def test_gate_passes_within_tolerance():
    baseline = _fake_result(0.80)
    current = _fake_result(0.785)  # -1.5pt drop, tolerance is -2pt
    gate = check_regression(baseline, current, fail_below_pts=-2.0)
    assert gate.passed is True


def test_gate_fails_on_regression_beyond_threshold():
    baseline = _fake_result(0.80)
    current = _fake_result(0.75)  # -5pt drop
    gate = check_regression(baseline, current, fail_below_pts=-2.0)
    assert gate.passed is False
    assert gate.delta_pts == pytest.approx(-5.0)


def test_gate_missing_retriever_raises():
    baseline = _fake_result(0.80)
    current = {"retrievers": {"dense": {"recall_at_k": {"5": 0.5}}}}
    with pytest.raises(KeyError):
        check_regression(baseline, current, retriever="hybrid", fail_below_pts=-2.0)
