"""Offline unit tests for MMR retriever integration and retrieval regression gate."""

from pathlib import Path

from langchain_core.documents import Document

from src.rag import retrieval_eval as re_
from src.rag import retrieval_gate as rg
from src.rag.retrieval.vectorstore import ManualIndex, build_index
from tests.fakes import BagOfWordsEmbeddings


def test_manual_index_mmr_integration_and_default_off() -> None:
    docs = [
        Document(page_content="Resetar senha no portal corporativo passo um.", metadata={"chunk_id": 0, "page": 1}),
        Document(page_content="Resetar senha no portal corporativo passo dois.", metadata={"chunk_id": 1, "page": 1}),
        Document(page_content="Configurar VPN corporativa e MFA no notebook.", metadata={"chunk_id": 2, "page": 2}),
        Document(page_content="Abrir chamado de suporte tecnico no service desk.", metadata={"chunk_id": 3, "page": 3}),
    ]
    emb = BagOfWordsEmbeddings()
    store = build_index(docs, emb)

    plain = ManualIndex(store, len(docs), "fp-plain", emb, hybrid=True, mmr_lambda=None)
    mmr = ManualIndex(store, len(docs), "fp-mmr", emb, hybrid=True, mmr_lambda=0.7, mmr_fetch_k=4)

    plain_hits = plain.search("resetar senha portal", k=3)
    mmr_hits = mmr.search("resetar senha portal", k=3)

    assert len(plain_hits) == 3
    assert len(mmr_hits) == 3
    # Best chunk stays first under MMR
    assert mmr_hits[0].document.metadata["chunk_id"] == plain_hits[0].document.metadata["chunk_id"]


def test_retrieval_gate_passes_baseline_and_detects_regression(tmp_path: Path) -> None:
    baseline = rg.json.loads(rg.BASELINE_FILE.read_text(encoding="utf-8"))
    fresh = rg.measure(k=baseline["k"])
    assert rg.regressions(baseline, fresh) == []

    # Simulate a regression beyond TOLERANCE on hybrid_rrf.recall
    degraded = rg.json.loads(rg.BASELINE_FILE.read_text(encoding="utf-8"))
    degraded["systems"]["hybrid_rrf"]["recall"]["mean"] -= 0.05
    failures = rg.regressions(baseline, degraded)
    assert any("hybrid_rrf.recall" in msg for msg in failures)
    assert set(re_.SYSTEMS).issubset(set(baseline["systems"]))
