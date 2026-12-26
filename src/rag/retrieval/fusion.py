"""Offline Reciprocal Rank Fusion (RRF) with per-document diversity."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankedChunk:
    """Single retrieved chunk from a retrieval source."""

    doc_id: str
    chunk_id: str
    text: str
    score: float
    source: str


@dataclass(frozen=True)
class FusedChunk:
    """Chunk after Reciprocal Rank Fusion across retrieval sources."""

    doc_id: str
    chunk_id: str
    text: str
    rrf_score: float
    sources: tuple[str, ...] = field(default_factory=tuple)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RankedChunk]],
    *,
    k: int = 60,
    top_k: int = 5,
    weights: dict[str, float] | None = None,
    max_per_doc: int | None = None,
) -> list[FusedChunk]:
    """Fuse multiple ranked retrieval lists using weighted RRF.

    Args:
        ranked_lists: Mapping of source name to ordered list of RankedChunk.
        k: RRF smoothing constant (must be > 0).
        top_k: Maximum number of fused chunks to return (must be > 0).
        weights: Optional per-source weight multiplier (defaults to 1.0).
        max_per_doc: Optional cap on chunks from the same doc_id.

    Returns:
        List of FusedChunk sorted by descending rrf_score.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if max_per_doc is not None and max_per_doc <= 0:
        raise ValueError("max_per_doc must be positive when set")

    source_weights = weights or {}
    scores: dict[tuple[str, str], float] = {}
    texts: dict[tuple[str, str], str] = {}
    sources_map: dict[tuple[str, str], list[str]] = {}

    for source_name, items in ranked_lists.items():
        weight = source_weights.get(source_name, 1.0)
        if weight < 0:
            raise ValueError(f"weight for {source_name} must be non-negative")
        for rank, item in enumerate(items, start=1):
            key = (item.doc_id, item.chunk_id)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            if key not in texts and item.text:
                texts[key] = item.text
            src_list = sources_map.setdefault(key, [])
            if source_name not in src_list:
                src_list.append(source_name)

    ordered = sorted(
        scores.items(),
        key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
    )

    fused: list[FusedChunk] = []
    doc_counts: dict[str, int] = {}
    for (doc_id, chunk_id), rrf_score in ordered:
        if max_per_doc is not None and doc_counts.get(doc_id, 0) >= max_per_doc:
            continue
        doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
        fused.append(
            FusedChunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                text=texts.get((doc_id, chunk_id), ""),
                rrf_score=round(rrf_score, 6),
                sources=tuple(sources_map[(doc_id, chunk_id)]),
            )
        )
        if len(fused) >= top_k:
            break

    return fused
