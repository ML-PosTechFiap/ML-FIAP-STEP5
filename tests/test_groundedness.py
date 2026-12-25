"""Offline unit tests for RAG groundedness and citation verification."""

from __future__ import annotations

from src.rag.groundedness import evaluate_groundedness, verify_citation_groundedness
from src.rag.retrieval.reranker import RankedEvidence


def test_verify_citation_groundedness_passes_for_valid_snippet() -> None:
    corpus = {"c-01": "If the power light is blinking amber, wait 2 minutes before unplugging."}
    citations = [
        RankedEvidence(
            doc_id="manual-1",
            chunk_id="c-01",
            score=0.92,
            snippet="If the power light is blinking amber, wait 2 minutes",
        )
    ]
    report = verify_citation_groundedness(
        answer="Wait 2 minutes when the power light is blinking amber.",
        citations=citations,
        corpus_chunks=corpus,
    )
    assert report.grounded is True
    assert report.citation_coverage == 1.0
    assert report.token_overlap >= 0.5
    assert report.missing_citations == ()


def test_verify_citation_groundedness_fails_for_hallucinated_snippet() -> None:
    corpus = {"c-01": "Connect the ethernet cable to the WAN port."}
    citations = [
        RankedEvidence(
            doc_id="manual-1",
            chunk_id="c-01",
            score=0.80,
            snippet="Press the secret turbo button for 5 seconds.",
        )
    ]
    report = verify_citation_groundedness(
        answer="Press the secret turbo button.",
        citations=citations,
        corpus_chunks=corpus,
    )
    assert report.grounded is False
    assert report.citation_coverage == 0.0
    assert report.missing_citations == ("c-01",)


def test_verify_citation_groundedness_rejects_empty_snippet() -> None:
    corpus = {"c-01": "Connect the ethernet cable to the WAN port."}
    citations = [RankedEvidence(doc_id="manual-1", chunk_id="c-01", score=0.80, snippet="")]
    report = verify_citation_groundedness(
        answer="Connect the ethernet cable.",
        citations=citations,
        corpus_chunks=corpus,
    )
    assert report.grounded is False
    assert report.citation_coverage == 0.0
    assert report.missing_citations == ("c-01",)


def test_evaluate_groundedness_aggregates_metrics() -> None:
    cases = [
        {
            "answer": "Wait 2 minutes for the amber power light.",
            "citations": [
                RankedEvidence(doc_id="d1", chunk_id="c1", score=0.9, snippet="amber power light, wait 2 minutes")
            ],
            "corpus_chunks": {"c1": "If you see an amber power light, wait 2 minutes."},
        },
        {
            "answer": "Completely unsupported claim.",
            "citations": [],
            "corpus_chunks": {"c1": "Some other text."},
        },
    ]
    metrics = evaluate_groundedness(cases)
    assert metrics["groundedness_rate"] == 0.5
    assert metrics["mean_citation_coverage"] == 0.5


def test_evaluate_groundedness_empty_and_whitespace_edges() -> None:
    assert evaluate_groundedness([]) == {
        "groundedness_rate": 0.0,
        "mean_citation_coverage": 0.0,
        "mean_token_overlap": 0.0,
    }

    report = verify_citation_groundedness(
        answer="   ",
        citations=[RankedEvidence(doc_id="d1", chunk_id="c1", score=0.5, snippet="   ")],
        corpus_chunks={"c1": "Valid chunk text."},
    )
    assert report.grounded is False
    assert report.citation_coverage == 0.0
    assert report.token_overlap == 0.0
    assert report.missing_citations == ("c1",)
