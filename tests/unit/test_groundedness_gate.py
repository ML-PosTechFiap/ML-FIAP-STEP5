"""Offline unit tests for the RAG groundedness and hallucination regression gate."""

from src.rag.groundedness import GroundednessCase
from src.rag.groundedness_gate import (
    GroundednessGateThresholds,
    check_sentence_groundedness,
    run_groundedness_gate,
)
from src.rag.retrieval.reranker import RankedEvidence


def _evidence(chunk_id: str, snippet: str) -> RankedEvidence:
    return RankedEvidence(doc_id="manual", chunk_id=chunk_id, score=0.9, snippet=snippet)


def test_sentence_groundedness_detects_hallucinated_sentence() -> None:
    evidence = ["Para resetar a senha, acesse o portal corporativo e clique em Esqueci minha senha."]
    answer = (
        "Acesse o portal corporativo e clique em Esqueci minha senha. "
        "Depois reinicie o roteador de rede da filial imediatamente."
    )
    res = check_sentence_groundedness(answer, evidence, min_sentence_overlap=0.25)
    assert res.total_sentences == 2
    assert res.supported_sentences == 1
    assert len(res.unsupported_sentences) == 1
    assert "roteador" in res.unsupported_sentences[0]
    assert res.hallucination_rate == 0.5


def test_groundedness_gate_passes_when_all_cases_grounded() -> None:
    cases: list[GroundednessCase] = [
        {
            "answer": "Acesse o portal corporativo e clique em Esqueci minha senha.",
            "citations": [_evidence("c1", "Acesse o portal corporativo e clique em Esqueci minha senha.")],
            "corpus_chunks": {"c1": "Guia: Acesse o portal corporativo e clique em Esqueci minha senha."},
        },
        {
            "answer": "Configure a VPN corporativa com autenticacao MFA no notebook.",
            "citations": [_evidence("c2", "Configure a VPN corporativa com autenticacao MFA no notebook.")],
            "corpus_chunks": {"c2": "Manual: Configure a VPN corporativa com autenticacao MFA no notebook."},
        },
    ]
    result = run_groundedness_gate(cases)
    assert result.passed is True
    assert result.failures == ()
    assert result.metrics["groundedness_rate"] == 1.0
    assert result.metrics["mean_citation_coverage"] == 1.0
    assert result.metrics["mean_hallucination_rate"] == 0.0


def test_groundedness_gate_fails_on_hallucination_or_missing_citation() -> None:
    cases: list[GroundednessCase] = [
        {
            "answer": "Reinicie o servidor principal e apague os logs de auditoria.",
            "citations": [_evidence("c1", "snippet inexistente no corpus")],
            "corpus_chunks": {"c1": "Texto completamente diferente sobre abertura de chamados."},
        }
    ]
    result = run_groundedness_gate(
        cases,
        thresholds=GroundednessGateThresholds(
            min_groundedness_rate=0.8,
            min_citation_coverage=0.9,
            max_hallucination_rate=0.2,
        ),
    )
    assert result.passed is False
    assert len(result.failures) == 3


def test_groundedness_gate_rejects_empty_cases() -> None:
    result = run_groundedness_gate([])
    assert result.passed is False
    assert len(result.failures) == 1
