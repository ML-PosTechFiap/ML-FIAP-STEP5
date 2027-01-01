"""Offline groundedness and sentence-level hallucination regression gate for RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag.groundedness import GroundednessCase, _tokens, evaluate_groundedness

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class SentenceGroundednessResult:
    """Sentence-level support analysis for a single RAG answer."""

    total_sentences: int
    supported_sentences: int
    unsupported_sentences: tuple[str, ...]
    hallucination_rate: float


@dataclass(frozen=True)
class GroundednessGateThresholds:
    """Thresholds for passing the offline groundedness regression gate."""

    min_groundedness_rate: float = 0.80
    min_citation_coverage: float = 0.90
    max_hallucination_rate: float = 0.20


@dataclass(frozen=True)
class GroundednessGateResult:
    """Outcome of running the groundedness regression gate."""

    passed: bool
    failures: tuple[str, ...]
    metrics: dict[str, float]


def check_sentence_groundedness(
    answer: str,
    evidence_texts: list[str],
    min_sentence_overlap: float = 0.25,
) -> SentenceGroundednessResult:
    """Check each non-trivial sentence in `answer` against `evidence_texts`."""
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    sentences = [s for s in raw_sentences if len(_tokens(s)) >= 3]
    if not sentences:
        return SentenceGroundednessResult(
            total_sentences=0,
            supported_sentences=0,
            unsupported_sentences=(),
            hallucination_rate=0.0,
        )

    ev_tokens = _tokens(" ".join(evidence_texts))
    unsupported: list[str] = []
    supported = 0
    for sentence in sentences:
        s_tokens = _tokens(sentence)
        overlap = len(s_tokens & ev_tokens) / max(len(s_tokens), 1)
        if overlap >= min_sentence_overlap:
            supported += 1
        else:
            unsupported.append(sentence)

    hallucination_rate = round(len(unsupported) / len(sentences), 4)
    return SentenceGroundednessResult(
        total_sentences=len(sentences),
        supported_sentences=supported,
        unsupported_sentences=tuple(unsupported),
        hallucination_rate=hallucination_rate,
    )


def run_groundedness_gate(
    cases: list[GroundednessCase],
    thresholds: GroundednessGateThresholds | None = None,
    min_overlap: float = 0.25,
) -> GroundednessGateResult:
    """Evaluate groundedness and sentence-level hallucination rate against gate thresholds."""
    cfg = thresholds or GroundednessGateThresholds()
    if not cases:
        return GroundednessGateResult(
            passed=False,
            failures=("Nenhum caso de avaliação fornecido para o gate de groundedness.",),
            metrics={"groundedness_rate": 0.0, "mean_citation_coverage": 0.0, "mean_hallucination_rate": 1.0},
        )

    agg = evaluate_groundedness(cases, min_overlap=min_overlap)
    hallucination_rates: list[float] = []
    for case in cases:
        valid_snippets = [
            c.snippet
            for c in case["citations"]
            if (chunk := case["corpus_chunks"].get(c.chunk_id)) is not None
            and c.snippet.strip()
            and c.snippet in chunk
        ]
        sent_res = check_sentence_groundedness(case["answer"], valid_snippets, min_sentence_overlap=min_overlap)
        hallucination_rates.append(sent_res.hallucination_rate)

    mean_hallucination = round(sum(hallucination_rates) / len(hallucination_rates), 4)
    metrics = {**agg, "mean_hallucination_rate": mean_hallucination}

    failures: list[str] = []
    if metrics["groundedness_rate"] < cfg.min_groundedness_rate:
        failures.append(
            f"groundedness_rate {metrics['groundedness_rate']:.4f} < {cfg.min_groundedness_rate:.4f}"
        )
    if metrics["mean_citation_coverage"] < cfg.min_citation_coverage:
        failures.append(
            f"mean_citation_coverage {metrics['mean_citation_coverage']:.4f} < {cfg.min_citation_coverage:.4f}"
        )
    if metrics["mean_hallucination_rate"] > cfg.max_hallucination_rate:
        failures.append(
            f"mean_hallucination_rate {metrics['mean_hallucination_rate']:.4f} > {cfg.max_hallucination_rate:.4f}"
        )

    return GroundednessGateResult(
        passed=len(failures) == 0,
        failures=tuple(failures),
        metrics=metrics,
    )
