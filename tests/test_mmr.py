"""Offline tests for MMR diversification."""

from __future__ import annotations

import pytest

from src.rag.retrieval.fusion import FusedChunk
from src.rag.retrieval.mmr import jaccard, mmr_select, redundancy


def _c(doc: str, text: str, score: float) -> FusedChunk:
    return FusedChunk(doc_id=doc, chunk_id="c1", text=text, rrf_score=score)


POOL = [
    _c("a", "reset your router by holding the reset button for ten seconds", 0.030),
    _c("b", "reset your router by holding the reset button for ten seconds today", 0.029),
    _c("c", "update the firmware from the admin panel under settings", 0.020),
    _c("d", "contact support to replace a faulty power adapter", 0.010),
]


def test_lambda_one_keeps_relevance_order() -> None:
    assert [c.doc_id for c in mmr_select(POOL, top_k=3, lambda_=1.0)] == ["a", "b", "c"]


def test_mmr_drops_near_duplicate_and_lowers_redundancy() -> None:
    plain = mmr_select(POOL, top_k=3, lambda_=1.0)
    diverse = mmr_select(POOL, top_k=3, lambda_=0.5)
    assert "b" not in [c.doc_id for c in diverse]
    assert redundancy(diverse).max_pairwise_similarity < redundancy(plain).max_pairwise_similarity
    assert diverse[0].doc_id == "a"


def test_deterministic_and_edge_cases() -> None:
    assert mmr_select(POOL, top_k=3, lambda_=0.5) == mmr_select(list(reversed(POOL)), top_k=3, lambda_=0.5)
    assert mmr_select([], top_k=3) == []
    assert len(mmr_select(POOL, top_k=10)) == 4
    assert redundancy(POOL[:1]).mean_pairwise_similarity == 0.0
    assert jaccard("", "") == 0.0


def test_validation() -> None:
    with pytest.raises(ValueError):
        mmr_select(POOL, top_k=0)
    with pytest.raises(ValueError):
        mmr_select(POOL, lambda_=1.5)
