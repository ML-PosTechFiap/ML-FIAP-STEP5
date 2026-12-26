"""Offline tests for Reciprocal Rank Fusion (RRF) hybrid retrieval."""

from __future__ import annotations

import pytest

from src.rag.retrieval.fusion import RankedChunk, reciprocal_rank_fusion


def test_rrf_boosts_chunks_present_in_multiple_sources() -> None:
    dense = [
        RankedChunk(doc_id="doc-a", chunk_id="c1", text="Dense only", score=0.95, source="dense"),
        RankedChunk(doc_id="doc-b", chunk_id="c2", text="Both sources", score=0.80, source="dense"),
    ]
    lexical = [
        RankedChunk(doc_id="doc-c", chunk_id="c3", text="Lexical only", score=0.90, source="lexical"),
        RankedChunk(doc_id="doc-b", chunk_id="c2", text="Both sources", score=0.85, source="lexical"),
    ]

    fused = reciprocal_rank_fusion({"dense": dense, "lexical": lexical}, k=60, top_k=3)

    assert len(fused) == 3
    assert fused[0].doc_id == "doc-b"
    assert fused[0].chunk_id == "c2"
    assert fused[0].sources == ("dense", "lexical")


def test_rrf_respects_weights_and_max_per_doc() -> None:
    dense = [
        RankedChunk(doc_id="doc-a", chunk_id="c1", text="A1", score=0.9, source="dense"),
        RankedChunk(doc_id="doc-a", chunk_id="c2", text="A2", score=0.8, source="dense"),
        RankedChunk(doc_id="doc-b", chunk_id="c1", text="B1", score=0.7, source="dense"),
    ]
    fused = reciprocal_rank_fusion(
        {"dense": dense},
        k=10,
        top_k=3,
        weights={"dense": 2.0},
        max_per_doc=1,
    )

    assert [(c.doc_id, c.chunk_id) for c in fused] == [("doc-a", "c1"), ("doc-b", "c1")]


def test_rrf_validates_inputs() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank_fusion({}, k=0)
    with pytest.raises(ValueError, match="top_k must be positive"):
        reciprocal_rank_fusion({}, top_k=0)
    with pytest.raises(ValueError, match="max_per_doc must be positive"):
        reciprocal_rank_fusion({}, max_per_doc=0)
    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion({"dense": []}, weights={"dense": -1.0})
