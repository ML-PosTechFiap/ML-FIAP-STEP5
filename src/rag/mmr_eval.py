"""Offline before/after evaluation of MMR diversification on the retrieval evaluation set.

Usage: uv run python -m src.rag.mmr_eval [--lambdas 1.0,0.7,0.5] [--fetch-k 12] [--top-k 4]

Uses the deterministic bag-of-words embeddings of the test doubles and the generated demo manual: no network, no
model download, no API key. Numbers are therefore comparable between runs, not with the MiniLM production numbers.
lambda=1.0 is the baseline (relevance order, identical to MMR off).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.rag.evaluation import EVAL_QUESTIONS
from src.rag.retrieval.mmr import jaccard
from src.rag.retrieval.vectorstore import ManualIndex


def _redundancy(texts: list[str]) -> float:
    sims = [jaccard(texts[i], texts[j]) for i in range(len(texts)) for j in range(i + 1, len(texts))]
    return float(np.mean(sims)) if sims else 0.0


def evaluate_mmr(index: ManualIndex, lambda_: float | None, top_k: int = 4, fetch_k: int = 12) -> dict[str, float]:
    index.mmr_lambda, index.mmr_fetch_k = lambda_, fetch_k
    ranks, redundancies = [], []
    for question, expected in EVAL_QUESTIONS:
        hits = index.search(question, k=top_k)
        pages = [hit.page for hit in hits]
        ranks.append(pages.index(expected) + 1 if expected in pages else None)
        redundancies.append(_redundancy([hit.document.page_content for hit in hits]))
    found = [r for r in ranks if r]
    return {
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        f"hit@{top_k}": len(found) / len(ranks),
        "mrr": sum(1 / r for r in found) / len(ranks),
        "redundancy": float(np.mean(redundancies)),
    }


def build_demo_index(directory: Path) -> ManualIndex:
    from scripts.generate_manual import build
    from tests.fakes import BagOfWordsEmbeddings

    build(directory / "orbitlink-ax3000-user-manual.pdf")
    return ManualIndex.from_folder(directory, BagOfWordsEmbeddings(), CHUNK_SIZE, CHUNK_OVERLAP, mmr_lambda=None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambdas", default="1.0,0.7,0.5")
    parser.add_argument("--fetch-k", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        index = build_demo_index(Path(tmp))
        print(f"questions={len(EVAL_QUESTIONS)} top_k={args.top_k} fetch_k={args.fetch_k} chunks={index.chunk_count}")
        for value in (float(v) for v in args.lambdas.split(",")):
            metrics = evaluate_mmr(index, value, args.top_k, args.fetch_k)
            print(f"lambda={value}: " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
