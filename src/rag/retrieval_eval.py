"""Offline retrieval evaluation: Recall@k, hit@k, MRR and nDCG@k of dense, BM25, hybrid (RRF) and hybrid+rerank.

Usage: uv run python -m src.rag.retrieval_eval [--k 4] [--write docs/retrieval-eval.json]

Design (no network, no model download, no API key; same demo manual and bag-of-words embeddings as `mmr_eval`):
- DEV = `EVAL_QUESTIONS` (page-level labels): the only place where anything is tuned (BM25 weight of the fusion).
- TEST = the "manual" questions of `data/eval/holdout90.json` (gold set, versioned). Relevant chunks = chunks on the
  expected page that contain an expected term (all chunks of the page when no term matches).
- Leakage control: questions are grouped by near-duplicate wording (token Jaccard >= GROUP_THRESHOLD, connected
  components); a TEST question that shares a group with any DEV question is dropped, so no group crosses DEV/TEST.
- Confidence intervals: percentile bootstrap resampling GROUPS (not questions), fixed seed; paired for differences.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.config import SEED
from src.rag.evaluation import EVAL_QUESTIONS, normalize_text
from src.rag.evidence import expand_query
from src.rag.retrieval.lexical import reciprocal_rank_fusion
from src.rag.retrieval.reranker import OfflineReranker
from src.rag.retrieval.vectorstore import ManualIndex

GOLD_FILE = Path(__file__).resolve().parents[2] / "data" / "eval" / "holdout90.json"
GROUP_THRESHOLD = 0.6
N_BOOT = 2000
RERANK_POOL = 10
SYSTEMS = ("dense", "bm25", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank")
BASELINE = "hybrid_rrf"  # what production does today (equal-weight RRF of dense and BM25)
METRICS = ("recall", "hit", "mrr", "ndcg")
_WORD = re.compile(r"[a-z0-9]+")


# --- gold set, groups, leakage -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldQuestion:
    question: str
    page: int
    terms: tuple[str, ...] = ()


def load_gold(path: Path = GOLD_FILE) -> list[GoldQuestion]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldQuestion(i["question"], int(i["expected_page"]), tuple(i.get("expected_terms") or ()))
        for i in items
        if i.get("group") == "manual" and i.get("expected_page") is not None
    ]


def dev_questions() -> list[GoldQuestion]:
    return [GoldQuestion(question, page) for question, page in EVAL_QUESTIONS]


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.casefold()))


def question_groups(questions: list[str], threshold: float = GROUP_THRESHOLD) -> np.ndarray:
    """Group id per question: connected components of (token Jaccard >= threshold) or identical normalized text."""
    sets = [_tokens(q) for q in questions]
    rows, cols = [], []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = len(sets[i] | sets[j])
            if union and (
                len(sets[i] & sets[j]) / union >= threshold
                or normalize_text(questions[i]) == normalize_text(questions[j])
            ):
                rows.append(i)
                cols.append(j)
    n = len(questions)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def split_without_leakage(dev: list[GoldQuestion], test: list[GoldQuestion]) -> tuple[list[GoldQuestion], dict]:
    """Drops from TEST every question whose group contains a DEV question. Returns the clean TEST and the audit."""
    groups = question_groups([q.question for q in dev] + [q.question for q in test])
    dev_groups = set(groups[: len(dev)].tolist())
    kept = [q for q, g in zip(test, groups[len(dev) :], strict=True) if g not in dev_groups]
    return kept, {"dev": len(dev), "test_before": len(test), "test_after": len(kept), "dropped": len(test) - len(kept)}


def leakage_count(dev: list[GoldQuestion], test: list[GoldQuestion]) -> int:
    """Number of groups that contain both a DEV and a TEST question (must be 0)."""
    groups = question_groups([q.question for q in dev] + [q.question for q in test])
    return len(set(groups[: len(dev)].tolist()) & set(groups[len(dev) :].tolist()))


# --- rankings ----------------------------------------------------------------------------------------------------


def _chunks(index: ManualIndex) -> list:
    return [index.store.docstore.search(index.store.index_to_docstore_id[i]) for i in range(index.chunk_count)]


def relevant_chunks(chunks: list, question: GoldQuestion) -> set[int]:
    on_page = [int(c.metadata["chunk_id"]) for c in chunks if int(c.metadata.get("page", 0)) == question.page]
    terms = [normalize_text(t) for t in question.terms]
    matching = [i for i in on_page if any(t in normalize_text(chunks[i].page_content) for t in terms)]
    return set(matching or on_page)


def score_arrays(index: ManualIndex, query: str) -> tuple[np.ndarray, np.ndarray]:
    """Dense cosine and BM25 score per chunk, computed exactly as `ManualIndex.search` does."""
    vector = np.array(index.embeddings.embed_query(expand_query(query)), dtype=float)
    vector /= max(float(np.linalg.norm(vector)), 1e-12)
    cosine = np.zeros(index.chunk_count)
    for document, score in index.store.similarity_search_with_score_by_vector(list(vector), k=index.chunk_count):
        cosine[int(document.metadata["chunk_id"])] = float(score)
    return cosine, index._bm25.scores(query)


def rank(index: ManualIndex, query: str, system: str, bm25_weight: float = 1.0) -> list[int]:
    cosine, bm25 = score_arrays(index, query)
    dense_order = list(np.argsort(-cosine, kind="stable"))
    if system == "dense":
        return [int(p) for p in dense_order]
    if system == "bm25":  # chunks with no shared word get no vote; they follow in dense order
        voted = [int(p) for p in np.argsort(-bm25, kind="stable") if bm25[p] > 0]
        return voted + [int(p) for p in dense_order if int(p) not in set(voted)]
    dense_vote = reciprocal_rank_fusion([cosine])
    bm25_vote = reciprocal_rank_fusion([bm25]) if bm25.any() else np.zeros(len(cosine))
    weight = 1.0 if system == "hybrid_rrf" else bm25_weight
    fused = dense_vote + weight * bm25_vote
    order = sorted((int(p) for p in dense_order), key=lambda p: (-fused[p], -cosine[p]))
    if system in ("hybrid_rrf", "hybrid_weighted"):
        return order
    if system == "hybrid_rerank":
        chunks = _chunks(index)
        pool = order[:RERANK_POOL]
        candidates = [
            {"doc_id": "manual", "chunk_id": str(p), "text": chunks[p].page_content, "score": float(cosine[p])}
            for p in pool
        ]
        reranked = [int(r.chunk_id) for r in OfflineReranker().rerank(query, candidates, top_k=len(pool))]
        return reranked + [p for p in order if p not in set(reranked)]
    raise ValueError(f"unknown system {system!r}")


# --- metrics -----------------------------------------------------------------------------------------------------


def metrics_at_k(ranked: list[int], relevant: set[int], k: int) -> dict[str, float]:
    top = ranked[:k]
    gains = [1.0 if p in relevant else 0.0 for p in top]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    first = next((i for i, g in enumerate(gains) if g), None)
    return {
        "recall": sum(gains) / len(relevant) if relevant else 0.0,
        "hit": 1.0 if first is not None else 0.0,
        "mrr": 1.0 / (first + 1) if first is not None else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def evaluate_system(
    index: ManualIndex, questions: list[GoldQuestion], system: str, k: int, bm25_weight: float = 1.0
) -> np.ndarray:
    """Array (n_questions, len(METRICS))."""
    chunks = _chunks(index)
    rows = []
    for q in questions:
        m = metrics_at_k(rank(index, q.question, system, bm25_weight), relevant_chunks(chunks, q), k)
        rows.append([m[name] for name in METRICS])
    return np.array(rows)


def group_bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Per-resample means of `values` (n,) or (n, m), resampling whole groups. Returns (n_boot, ...)."""
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(ids), len(ids))
        rows = np.concatenate([members[i] for i in picked])
        out.append(values[rows].mean(axis=0))
    return np.array(out)


def summarize(
    values: np.ndarray, groups: np.ndarray, baseline: np.ndarray | None = None
) -> dict[str, dict[str, float]]:
    """Mean and 95% group-bootstrap CI per metric; with a baseline, also the paired difference and its CI."""
    boot = group_bootstrap(values if baseline is None else values - baseline, groups)
    result = {}
    for j, name in enumerate(METRICS):
        mean = float((values if baseline is None else values - baseline)[:, j].mean())
        low, high = np.percentile(boot[:, j], [2.5, 97.5])
        result[name] = {"mean": round(mean, 4), "low": round(float(low), 4), "high": round(float(high), 4)}
    return result


def tune_bm25_weight(
    index: ManualIndex, dev: list[GoldQuestion], k: int, grid=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
) -> float:
    """BM25 weight with the best mean nDCG@k on DEV (ties go to the weight closest to 1.0 = production)."""
    scored = [
        (evaluate_system(index, dev, "hybrid_weighted", k, w)[:, METRICS.index("ndcg")].mean(), -abs(w - 1.0), w)
        for w in grid
    ]
    return max(scored)[2]


def run(index: ManualIndex, k: int = 4) -> dict:
    dev = dev_questions()
    test, audit = split_without_leakage(dev, load_gold())
    weight = tune_bm25_weight(index, dev, k)
    groups = question_groups([q.question for q in test])
    values = {s: evaluate_system(index, test, s, k, weight) for s in SYSTEMS}
    report = {
        "k": k,
        "chunks": index.chunk_count,
        "split": {
            **audit,
            "groups_crossing_dev_test": leakage_count(dev, test),
            "test_groups": int(len(set(groups.tolist()))),
        },
        "tuned_bm25_weight_on_dev": weight,
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "group"},
        "systems": {s: summarize(v, groups) for s, v in values.items()},
        "vs_baseline": {s: summarize(values[s], groups, values[BASELINE]) for s in SYSTEMS if s != BASELINE},
    }
    return report


def build_demo_index(directory: Path) -> ManualIndex:
    from src.rag.mmr_eval import build_demo_index as build

    return build(directory)


def format_report(report: dict) -> str:
    lines = [
        f"k={report['k']} chunks={report['chunks']} split={report['split']} "
        f"bm25_weight(dev)={report['tuned_bm25_weight_on_dev']}"
    ]
    for system, summary in report["systems"].items():
        cells = " ".join(
            f"{m}={summary[m]['mean']:.3f} [{summary[m]['low']:.3f},{summary[m]['high']:.3f}]" for m in METRICS
        )
        lines.append(f"{system:16s} {cells}")
    for system, summary in report["vs_baseline"].items():
        cells = " ".join(
            f"{m}={summary[m]['mean']:+.3f} [{summary[m]['low']:+.3f},{summary[m]['high']:+.3f}]" for m in METRICS
        )
        lines.append(f"{system:16s} minus {BASELINE}: {cells}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--write", type=Path, help="write the report as JSON")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = run(build_demo_index(Path(tmp)), args.k)
    print(format_report(report))
    if args.write:
        args.write.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
