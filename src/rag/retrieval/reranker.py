"""Offline deterministic re-ranker for top-K retrieved RAG evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class RankedEvidence:
    """Single re-ranked evidence item with verifiable source metadata."""

    doc_id: str
    chunk_id: str
    score: float
    snippet: str


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class OfflineReranker:
    """Re-ranks top-K retrieved chunks using lexical overlap and phrase match."""

    def rerank(self, query: str, candidates: list[dict[str, object]], top_k: int = 5) -> list[RankedEvidence]:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        q_tokens = _tokenize(query)
        q_lower = query.strip().lower()
        scored: list[RankedEvidence] = []

        for item in candidates:
            doc_id = str(item.get("doc_id", ""))
            chunk_id = str(item.get("chunk_id", ""))
            snippet = str(item.get("snippet", item.get("text", "")))
            base_score = float(item.get("score") or 0.0)

            c_tokens = _tokenize(snippet)
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            phrase_bonus = 0.25 if q_lower and q_lower in snippet.lower() else 0.0
            final_score = round(0.5 * base_score + 0.5 * overlap + phrase_bonus, 6)

            scored.append(
                RankedEvidence(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    score=final_score,
                    snippet=snippet,
                )
            )

        scored.sort(key=lambda r: (-r.score, r.doc_id, r.chunk_id))
        return scored[:top_k]
