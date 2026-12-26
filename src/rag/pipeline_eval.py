"""Unified offline RAG evaluation pipeline combining retrieval reranking, groundedness, and previous.json rotation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from src.rag.evaluation import benchmark_reranker
from src.rag.groundedness import GroundednessCase, evaluate_groundedness
from src.rag.retrieval.reranker import OfflineReranker


class PipelineEvalCase(TypedDict):
    """Single end-to-end offline RAG evaluation case."""

    query: str
    relevant_ids: set[str]
    candidates: list[dict[str, object]]
    answer: str
    corpus_chunks: dict[str, str]


def run_offline_rag_eval(cases: list[PipelineEvalCase], k: int = 5) -> dict[str, object]:
    """Run offline retrieval rerank benchmark + groundedness evaluation over the same cases."""
    reranker = OfflineReranker()
    rerank_cases: list[dict[str, object]] = [
        {
            "query": c["query"],
            "relevant_ids": c["relevant_ids"],
            "candidates": c["candidates"],
        }
        for c in cases
    ]
    retrieval_metrics = benchmark_reranker(rerank_cases, k=k)

    groundedness_cases: list[GroundednessCase] = [
        {
            "answer": c["answer"],
            "citations": reranker.rerank(c["query"], c["candidates"], top_k=k),
            "corpus_chunks": c["corpus_chunks"],
        }
        for c in cases
    ]
    groundedness_metrics = evaluate_groundedness(groundedness_cases)

    return {
        "total_cases": len(cases),
        "retrieval": retrieval_metrics,
        "groundedness": groundedness_metrics,
    }


def write_eval_with_previous(report: dict[str, object], out_dir: Path) -> Path:
    """Atomically rotate existing report.json to previous.json and write the new report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    prev_path = out_dir / "previous.json"

    if report_path.exists():
        try:
            json.loads(report_path.read_text(encoding="utf-8"))
            tmp_prev = out_dir / ".previous.json.tmp"
            tmp_prev.write_bytes(report_path.read_bytes())
            tmp_prev.replace(prev_path)
        except (OSError, ValueError):
            pass

    tmp_report = out_dir / ".report.json.tmp"
    tmp_report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    tmp_report.replace(report_path)
    return report_path
