"""Offline unit tests for the RAG regression gate."""

from __future__ import annotations

from src.rag.regression_gate import compare_eval_reports


def _sample_report(mrr: float, recall: float, grounded: float, coverage: float) -> dict[str, object]:
    return {
        "retrieval": {"after": {"mrr_at_5": mrr, "recall_at_5": recall}},
        "groundedness": {"groundedness_rate": grounded, "mean_citation_coverage": coverage},
    }


def test_regression_gate_passes_without_previous() -> None:
    curr = _sample_report(0.9, 1.0, 0.95, 1.0)
    res = compare_eval_reports(curr, None)
    assert res.passed is True
    assert res.regressions == ()


def test_regression_gate_detects_drop_beyond_threshold() -> None:
    prev = _sample_report(0.9, 1.0, 0.95, 1.0)
    curr = _sample_report(0.85, 1.0, 0.90, 1.0)
    res = compare_eval_reports(curr, prev, max_drop=0.02)
    assert res.passed is False
    assert res.regressions == ("mrr_at_5", "groundedness_rate")
    assert res.deltas["mrr_at_5"] == -0.05


def test_regression_gate_allows_small_noise_within_threshold() -> None:
    prev = _sample_report(0.9, 1.0, 0.95, 1.0)
    curr = _sample_report(0.89, 1.0, 0.94, 1.0)
    res = compare_eval_reports(curr, prev, max_drop=0.02)
    assert res.passed is True
    assert res.regressions == ()
