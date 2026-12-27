"""Offline Maximal Marginal Relevance (MMR) diversification of fused chunks.

Reduces near-duplicate evidence in the final top-K without embeddings or network: similarity is token Jaccard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag.retrieval.fusion import FusedChunk

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN.findall(text.lower()))


def _jaccard_sets(ta: frozenset[str], tb: frozenset[str]) -> float:
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def jaccard(a: str, b: str) -> float:
    """Token Jaccard similarity in [0, 1]; two empty texts are 0."""
    return _jaccard_sets(_tokens(a), _tokens(b))


def mmr_select(chunks: list[FusedChunk], *, top_k: int = 5, lambda_: float = 0.7) -> list[FusedChunk]:
    """Greedy MMR: score = lambda * relevance(normalized rrf) - (1 - lambda) * max similarity to selected.

    Premise: rrf_score is non-negative (RRF scores are sums of positive terms); the relevance is divided by the
    best score, so a negative score would invert the ranking. It is rejected with ValueError instead of guessed.
    lambda_=1.0 keeps the original relevance order; lambda_=0.0 picks the best chunk first, then the least similar
    ones. Exact ties break by (doc_id, chunk_id), so the result does not depend on the input order.
    Each chunk is tokenized once, not once per comparison.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be in [0, 1]")
    if any(c.rrf_score < 0 for c in chunks):
        raise ValueError("rrf_score must be non-negative")
    if not chunks:
        return []
    peak = max(c.rrf_score for c in chunks) or 1.0
    remaining = sorted(chunks, key=lambda c: (-c.rrf_score, c.doc_id, c.chunk_id))
    tokens = {id(c): _tokens(c.text) for c in remaining}
    selected: list[FusedChunk] = []
    while remaining and len(selected) < top_k:
        scored = [
            (
                lambda_ * c.rrf_score / peak
                - (1 - lambda_) * max((_jaccard_sets(tokens[id(c)], tokens[id(s)]) for s in selected), default=0.0),
                c,
            )
            for c in remaining
        ]
        top_value = max(v for v, _ in scored)
        best = next(c for v, c in scored if v >= top_value - 1e-12)  # remaining is pre-sorted: stable tie-break
        selected.append(best)
        remaining.remove(best)
    return selected


@dataclass(frozen=True)
class RedundancyReport:
    mean_pairwise_similarity: float
    max_pairwise_similarity: float


def redundancy(chunks: list[FusedChunk]) -> RedundancyReport:
    """Intra-list redundancy: mean/max pairwise Jaccard among chunks (0 for fewer than two)."""
    sets = [_tokens(c.text) for c in chunks]
    sims = [_jaccard_sets(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    if not sims:
        return RedundancyReport(0.0, 0.0)
    return RedundancyReport(round(sum(sims) / len(sims), 6), round(max(sims), 6))
