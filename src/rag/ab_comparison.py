"""Offline paired-bootstrap A/B comparison for RAG retrieval variants."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ABComparisonResult:
    """Result of a paired-bootstrap comparison between two retrieval variants."""

    n_queries: int
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    statistically_significant: bool
    verdict: str


def compare_retrieval_variants(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> ABComparisonResult:
    """Compare per-query scores of two retrieval variants using paired bootstrap.

    Args:
        baseline_scores: Per-query metric values (e.g., MRR@5 or Recall@5) for baseline.
        candidate_scores: Per-query metric values for candidate, aligned by query.
        n_bootstrap: Number of bootstrap resamples (must be >= 100).
        seed: Random seed for reproducibility.
        alpha: Significance level for two-sided confidence interval (0 < alpha < 1).

    Returns:
        ABComparisonResult with means, delta, confidence interval, and verdict.
    """
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have equal length")
    if not baseline_scores:
        raise ValueError("score lists must not be empty")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")

    n = len(baseline_scores)
    diffs = [c - b for b, c in zip(baseline_scores, candidate_scores, strict=True)]
    baseline_mean = sum(baseline_scores) / n
    candidate_mean = sum(candidate_scores) / n
    delta = candidate_mean - baseline_mean

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_deltas.append(sample_sum / n)
    boot_deltas.sort()

    low_idx = max(0, int((alpha / 2.0) * n_bootstrap))
    high_idx = min(n_bootstrap - 1, int((1.0 - alpha / 2.0) * n_bootstrap))
    ci_low = boot_deltas[low_idx]
    ci_high = boot_deltas[high_idx]

    if ci_low > 0:
        significant = True
        verdict = "improved"
    elif ci_high < 0:
        significant = True
        verdict = "regressed"
    else:
        significant = False
        verdict = "inconclusive"

    return ABComparisonResult(
        n_queries=n,
        baseline_mean=round(baseline_mean, 4),
        candidate_mean=round(candidate_mean, 4),
        delta=round(delta, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        statistically_significant=significant,
        verdict=verdict,
    )


def format_ab_markdown(metric_name: str, result: ABComparisonResult) -> str:
    """Render an ABComparisonResult as a concise Markdown table."""
    return (
        f"| Metric | N | Baseline | Candidate | Delta | 95% CI | Verdict |\n"
        f"|---|---:|---:|---:|---:|---|---|\n"
        f"| {metric_name} | {result.n_queries} | {result.baseline_mean:.4f} | "
        f"{result.candidate_mean:.4f} | {result.delta:+.4f} | "
        f"[{result.ci_low:+.4f}, {result.ci_high:+.4f}] | {result.verdict} |"
    )
