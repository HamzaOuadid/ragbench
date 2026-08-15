"""CI regression gate: compare an eval run against a committed baseline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_FAIL_BELOW_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*pt\s*$", re.IGNORECASE)


def parse_fail_below(spec: str) -> float:
    """Parse a threshold like '-2pt' into -2.0 (percentage points)."""
    m = _FAIL_BELOW_RE.match(spec)
    if not m:
        raise ValueError(f"--fail-below must look like '-2pt', got {spec!r}")
    return float(m.group(1))


@dataclass
class GateResult:
    passed: bool
    baseline_value: float
    current_value: float
    delta_pts: float
    message: str


def check_regression(
    baseline: dict,
    current: dict,
    retriever: str = "hybrid",
    metric: str = "recall_at_5",
    fail_below_pts: float = -2.0,
) -> GateResult:
    """Compare `current` eval output against a committed `baseline` (both
    from `EvalResult.to_dict()`), gating on one retriever/metric.

    Fails (passed=False) when the metric drops by more than `fail_below_pts`
    percentage points relative to the baseline.
    """
    baseline_retrievers = baseline.get("retrievers", baseline)
    current_retrievers = current.get("retrievers", current)

    if retriever not in baseline_retrievers:
        raise KeyError(f"retriever {retriever!r} not present in baseline")
    if retriever not in current_retrievers:
        raise KeyError(f"retriever {retriever!r} not present in current results")

    baseline_value = _extract_metric(baseline_retrievers[retriever], metric)
    current_value = _extract_metric(current_retrievers[retriever], metric)

    delta_pts = (current_value - baseline_value) * 100
    passed = delta_pts >= fail_below_pts

    message = (
        f"{retriever}.{metric}: baseline={baseline_value:.4f} current={current_value:.4f} "
        f"delta={delta_pts:+.2f}pt (fail-below={fail_below_pts:+.1f}pt) -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return GateResult(passed=passed, baseline_value=baseline_value, current_value=current_value, delta_pts=delta_pts, message=message)


def _extract_metric(retriever_result: dict, metric: str) -> float:
    """Pull e.g. 'recall_at_5' out of a to_dict()'d RetrieverEvalResult.

    to_dict() nests per-k metrics under recall_at_k/precision_at_k dicts
    keyed by string k (e.g. {"5": 0.8}); this flattens 'recall_at_5' /
    'precision_at_10' style names into that lookup, and falls through to a
    top-level key for scalars like 'mrr'.
    """
    for prefix, container_key in (("recall_at_", "recall_at_k"), ("precision_at_", "precision_at_k")):
        if metric.startswith(prefix):
            k = metric[len(prefix):]
            return float(retriever_result[container_key][k])
    return float(retriever_result[metric])


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
