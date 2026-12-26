"""Offline tests for paired-bootstrap RAG A/B comparison."""

from __future__ import annotations

import pytest

from src.rag.ab_comparison import compare_retrieval_variants, format_ab_markdown


def test_ab_comparison_detects_significant_improvement() -> None:
    baseline = [0.2, 0.3, 0.25, 0.4, 0.35, 0.2, 0.3, 0.25]
    candidate = [0.7, 0.8, 0.75, 0.9, 0.85, 0.7, 0.8, 0.75]

    res = compare_retrieval_variants(baseline, candidate, n_bootstrap=500, seed=42)

    assert res.statistically_significant is True
    assert res.verdict == "improved"
    assert res.delta > 0.4
    assert res.ci_low > 0


def test_ab_comparison_detects_regression() -> None:
    baseline = [0.8, 0.9, 0.85, 0.75, 0.8, 0.9]
    candidate = [0.2, 0.3, 0.25, 0.15, 0.2, 0.3]

    res = compare_retrieval_variants(baseline, candidate, n_bootstrap=500, seed=42)

    assert res.statistically_significant is True
    assert res.verdict == "regressed"
    assert res.ci_high < 0


def test_ab_comparison_inconclusive_on_identical_scores() -> None:
    scores = [0.5, 0.6, 0.7, 0.4]
    res = compare_retrieval_variants(scores, scores, n_bootstrap=200, seed=7)

    assert res.statistically_significant is False
    assert res.verdict == "inconclusive"
    assert res.delta == 0.0
    md = format_ab_markdown("MRR@5", res)
    assert "| MRR@5 | 4 |" in md


def test_ab_comparison_validates_inputs() -> None:
    with pytest.raises(ValueError, match="equal length"):
        compare_retrieval_variants([0.5], [0.5, 0.6])
    with pytest.raises(ValueError, match="empty"):
        compare_retrieval_variants([], [])
    with pytest.raises(ValueError, match="n_bootstrap"):
        compare_retrieval_variants([0.5], [0.6], n_bootstrap=10)
    with pytest.raises(ValueError, match="alpha"):
        compare_retrieval_variants([0.5], [0.6], alpha=1.5)
