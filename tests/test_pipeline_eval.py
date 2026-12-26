"""Offline tests for the unified RAG evaluation pipeline and previous.json rotation."""

from __future__ import annotations

import json
from pathlib import Path

from src.rag.pipeline_eval import PipelineEvalCase, run_offline_rag_eval, write_eval_with_previous


def test_run_offline_rag_eval_combines_retrieval_and_groundedness() -> None:
    cases: list[PipelineEvalCase] = [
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
            "answer": "Wait 2 minutes when the power light is blinking amber.",
            "corpus_chunks": {
                "c-1": "Connect the ethernet cable.",
                "c-2": "If the power light is blinking amber, wait 2 minutes.",
            },
        }
    ]
    report = run_offline_rag_eval(cases, k=5)
    assert report["total_cases"] == 1
    assert report["retrieval"]["after"]["mrr_at_5"] == 1.0  # type: ignore[index]
    assert report["retrieval"]["after"]["recall_at_5"] == 1.0  # type: ignore[index]
    assert report["groundedness"]["groundedness_rate"] == 1.0  # type: ignore[index]
    assert report["groundedness"]["mean_citation_coverage"] == 1.0  # type: ignore[index]


def test_write_eval_with_previous_rotates_atomically(tmp_path: Path) -> None:
    out_dir = tmp_path / "quality"
    first = {"total_cases": 1, "version": 1}
    second = {"total_cases": 2, "version": 2}

    write_eval_with_previous(first, out_dir)
    assert (out_dir / "report.json").exists()
    assert not (out_dir / "previous.json").exists()

    write_eval_with_previous(second, out_dir)
    assert json.loads((out_dir / "report.json").read_text(encoding="utf-8"))["version"] == 2
    assert json.loads((out_dir / "previous.json").read_text(encoding="utf-8"))["version"] == 1
