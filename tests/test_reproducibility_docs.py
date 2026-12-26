"""Offline reproducibility test for commands and modules documented in the STAR dossier."""

from __future__ import annotations

import os

from src.guardrails.injection_detector import detect_prompt_injection, mask_and_check_pii
from src.rag.groundedness import evaluate_groundedness
from src.rag.regression_gate import compare_eval_reports
from src.rag.retrieval.reranker import OfflineReranker


def test_documented_offline_pipeline_runs_without_paid_keys(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "offline")
    assert os.environ["LLM_PROVIDER"] == "offline"

    reranker = OfflineReranker()
    ranked = reranker.rerank(
        "blinking amber power light",
        [
            {
                "doc_id": "d1",
                "chunk_id": "c1",
                "score": 0.8,
                "snippet": "If power light is blinking amber, wait 2 minutes.",
            }
        ],
        top_k=1,
    )
    assert len(ranked) == 1

    g = evaluate_groundedness(
        [
            {
                "answer": "Wait 2 minutes when power light is blinking amber.",
                "citations": ranked,
                "corpus_chunks": {"c1": "If power light is blinking amber, wait 2 minutes."},
            }
        ]
    )
    assert g["groundedness_rate"] == 1.0

    gate = compare_eval_reports({"groundedness": g}, None)
    assert gate.passed is True

    assert detect_prompt_injection("How do I reboot the router?").blocked is False
    assert mask_and_check_pii("CPF 123.456.789-00").detected_types == ("CPF",)
