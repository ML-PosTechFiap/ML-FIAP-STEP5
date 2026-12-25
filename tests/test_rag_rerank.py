"""Offline tests for OfflineReranker and MRR@5 / Recall@5 benchmark."""

from __future__ import annotations

import pytest

from src.rag.evaluation import benchmark_reranker, mrr_at_k, recall_at_k
from src.rag.retrieval.reranker import OfflineReranker


def test_offline_reranker_returns_exact_snippet_and_metadata() -> None:
    reranker = OfflineReranker()
    candidates = [
        {
            "doc_id": "manual-1",
            "chunk_id": "c-01",
            "score": 0.9,
            "snippet": "Unplug the power cable for 10 seconds.",
        },
        {
            "doc_id": "manual-1",
            "chunk_id": "c-02",
            "score": 0.6,
            "snippet": "Resetting the router keeps your Wi-Fi password if you press Reboot.",
        },
    ]
    ranked = reranker.rerank("router keeps your wi-fi password", candidates, top_k=2)
    assert len(ranked) == 2
    assert ranked[0].doc_id == "manual-1"
    assert ranked[0].chunk_id == "c-02"
    assert ranked[0].snippet == "Resetting the router keeps your Wi-Fi password if you press Reboot."
    assert ranked[0].score > ranked[1].score


def test_mrr_and_recall_and_benchmark_reranker() -> None:
    assert mrr_at_k(["a", "b", "c"], {"b"}, k=5) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=5) == 0.5

    cases = [
        {
            "query": "blinking amber power light",
            "relevant_ids": {"c-2"},
            "candidates": [
                {"doc_id": "d1", "chunk_id": "c-1", "score": 0.8, "snippet": "Connect the ethernet cable."},
                {
                    "doc_id": "d1",
                    "chunk_id": "c-2",
                    "score": 0.5,
                    "snippet": "If the power light is blinking amber, wait 2 minutes.",
                },
            ],
        }
    ]
    report = benchmark_reranker(cases, k=5)
    assert report["after"]["mrr_at_5"] >= report["before"]["mrr_at_5"]
    assert report["after"]["recall_at_5"] >= report["before"]["recall_at_5"]
    assert report["after"]["mrr_at_5"] == 1.0
    assert report["after"]["recall_at_5"] == 1.0


def test_recall_at_k_deduplicates_ranked_ids() -> None:
    assert recall_at_k(["c-1", "c-1", "c-2"], {"c-1", "c-2"}, k=3) == 1.0
    assert recall_at_k(["c-1", "c-1"], {"c-1", "c-2"}, k=2) == 0.5


def test_offline_reranker_supports_portuguese_accents() -> None:
    reranker = OfflineReranker()
    candidates = [
        {
            "doc_id": "manual-pt",
            "chunk_id": "c-1",
            "score": 0.9,
            "snippet": "Verifique os cabos de energia.",
        },
        {
            "doc_id": "manual-pt",
            "chunk_id": "c-2",
            "score": 0.6,
            "snippet": "A configuração da autenticação não funciona sem conexão.",
        },
    ]
    ranked = reranker.rerank("configuração autenticação conexão", candidates, top_k=2)
    assert ranked[0].chunk_id == "c-2"
    assert ranked[0].score > ranked[1].score


def test_offline_reranker_handles_none_score_and_negative_top_k() -> None:
    reranker = OfflineReranker()
    candidates = [
        {
            "doc_id": "manual-1",
            "chunk_id": "c-1",
            "score": None,
            "snippet": "Restart the router.",
        }
    ]
    ranked = reranker.rerank("router", candidates, top_k=1)
    assert len(ranked) == 1
    assert ranked[0].chunk_id == "c-1"
    assert ranked[0].score > 0.0

    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("router", candidates, top_k=-1)
