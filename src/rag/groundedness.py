"""Offline groundedness and citation verification for RAG responses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypedDict

from src.rag.retrieval.reranker import RankedEvidence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class GroundednessReport:
    """Result of verifying whether an answer and its citations are grounded in retrieved chunks."""

    grounded: bool
    citation_coverage: float
    token_overlap: float
    missing_citations: tuple[str, ...]


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def verify_citation_groundedness(
    answer: str,
    citations: list[RankedEvidence],
    corpus_chunks: dict[str, str],
    min_overlap: float = 0.25,
) -> GroundednessReport:
    """Verify that every citation snippet exists in corpus_chunks and supports the answer."""
    if not citations:
        return GroundednessReport(
            grounded=False,
            citation_coverage=0.0,
            token_overlap=0.0,
            missing_citations=(),
        )

    missing: list[str] = []
    valid_snippets: list[str] = []
    for c in citations:
        chunk_text = corpus_chunks.get(c.chunk_id)
        if chunk_text is None or not c.snippet.strip() or c.snippet not in chunk_text:
            missing.append(c.chunk_id)
        else:
            valid_snippets.append(c.snippet)

    coverage = len(valid_snippets) / len(citations)
    ans_tokens = _tokens(answer)
    ev_tokens = _tokens(" ".join(valid_snippets))
    overlap = len(ans_tokens & ev_tokens) / max(len(ans_tokens), 1) if ans_tokens else 0.0

    grounded = len(missing) == 0 and coverage == 1.0 and overlap >= min_overlap
    return GroundednessReport(
        grounded=grounded,
        citation_coverage=round(coverage, 4),
        token_overlap=round(overlap, 4),
        missing_citations=tuple(missing),
    )


class GroundednessCase(TypedDict):
    """Input case for offline groundedness evaluation."""

    answer: str
    citations: list[RankedEvidence]
    corpus_chunks: dict[str, str]


def evaluate_groundedness(cases: list[GroundednessCase], min_overlap: float = 0.25) -> dict[str, float]:
    """Compute aggregate groundedness_rate and mean citation_coverage offline."""
    if not cases:
        return {"groundedness_rate": 0.0, "mean_citation_coverage": 0.0, "mean_token_overlap": 0.0}

    reports = [
        verify_citation_groundedness(
            answer=case["answer"],
            citations=case["citations"],
            corpus_chunks=case["corpus_chunks"],
            min_overlap=min_overlap,
        )
        for case in cases
    ]
    n = len(reports)
    return {
        "groundedness_rate": round(sum(1 for r in reports if r.grounded) / n, 4),
        "mean_citation_coverage": round(sum(r.citation_coverage for r in reports) / n, 4),
        "mean_token_overlap": round(sum(r.token_overlap for r in reports) / n, 4),
    }
