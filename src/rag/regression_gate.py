"""Offline regression gate comparing current RAG evaluation report against previous.json."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RegressionGateResult:
    """Outcome of comparing current vs previous RAG evaluation metrics."""

    passed: bool
    deltas: dict[str, float]
    regressions: tuple[str, ...]


def _extract_metrics(report: dict[str, object]) -> dict[str, float]:
    retrieval = report.get("retrieval", {})
    after = retrieval.get("after", {}) if isinstance(retrieval, dict) else {}
    groundedness = report.get("groundedness", {})
    if not isinstance(after, dict):
        after = {}
    if not isinstance(groundedness, dict):
        groundedness = {}

    return {
        "mrr_at_5": float(after.get("mrr_at_5", 0.0)),
        "recall_at_5": float(after.get("recall_at_5", 0.0)),
        "groundedness_rate": float(groundedness.get("groundedness_rate", 0.0)),
        "mean_citation_coverage": float(groundedness.get("mean_citation_coverage", 0.0)),
    }


def compare_eval_reports(
    current: dict[str, object],
    previous: dict[str, object] | None,
    max_drop: float = 0.02,
) -> RegressionGateResult:
    """Check that no tracked RAG metric drops by more than max_drop compared to previous."""
    curr_m = _extract_metrics(current)
    if previous is None:
        return RegressionGateResult(passed=True, deltas={k: 0.0 for k in curr_m}, regressions=())

    prev_m = _extract_metrics(previous)
    deltas: dict[str, float] = {}
    regressions: list[str] = []

    for key, curr_val in curr_m.items():
        prev_val = prev_m.get(key, 0.0)
        delta = round(curr_val - prev_val, 4)
        deltas[key] = delta
        if delta < -max_drop:
            regressions.append(key)

    return RegressionGateResult(
        passed=len(regressions) == 0,
        deltas=deltas,
        regressions=tuple(regressions),
    )
