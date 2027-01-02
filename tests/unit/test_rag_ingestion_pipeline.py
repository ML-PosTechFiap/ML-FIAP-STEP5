"""Offline tests for the versioned, validated, and atomic RAG ingestion pipeline."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from api.routes.health import router as health_router
from src.rag.ingestion.manifest import load_manifest
from src.rag.ingestion.pipeline import MANIFEST_FILENAME, run_ingestion_pipeline
from src.rag.ingestion.validator import IngestionValidationError, validate_chunks, validate_index_sanity
from tests.fakes import BagOfWordsEmbeddings


def _minimal_pdf_bytes(text: str) -> bytes:
    """Build a minimal valid single-page PDF containing `text` (pure Python, no extra deps)."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray()
    for obj in objects:
        offsets.append(len(header) + len(body))
        body.extend(obj)
    xref_start = len(header) + len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode("ascii")
    )
    return header + bytes(body) + b"".join(xref) + trailer


def test_ingestion_generates_manifest_with_exact_hashes_and_stats(tmp_path: Path) -> None:
    manuals_dir = tmp_path / "manuals"
    manuals_dir.mkdir()
    pdf_path = manuals_dir / "manual_a.pdf"
    pdf_bytes = _minimal_pdf_bytes("Resetar senha no portal de suporte corporativo passo a passo.")
    pdf_path.write_bytes(pdf_bytes)

    cache_dir = tmp_path / "vectorstore"
    result = run_ingestion_pipeline(
        manuals_dir,
        BagOfWordsEmbeddings(),
        cache_dir=cache_dir,
        model_name="offline-fake-v1",
        chunk_size=200,
        chunk_overlap=20,
    )

    assert result.skipped is False
    assert result.manifest is not None
    manifest_file = cache_dir / MANIFEST_FILENAME
    assert manifest_file.exists()

    loaded = load_manifest(manifest_file)
    assert loaded is not None
    assert loaded.embedding_model == "offline-fake-v1"
    assert loaded.document_count == 1
    assert loaded.page_count == 1
    assert loaded.chunk_count >= 1
    assert loaded.documents[0].filename == "manual_a.pdf"
    assert loaded.documents[0].sha256 == hashlib.sha256(pdf_bytes).hexdigest()
    assert loaded.chunk_size_stats.min > 0
    assert loaded.chunk_size_stats.min <= loaded.chunk_size_stats.mean <= loaded.chunk_size_stats.max


def test_ingestion_is_idempotent_and_force_rebuilds(tmp_path: Path) -> None:
    manuals_dir = tmp_path / "manuals"
    manuals_dir.mkdir()
    (manuals_dir / "manual_a.pdf").write_bytes(
        _minimal_pdf_bytes("Configurar VPN corporativa e autenticacao MFA no notebook.")
    )
    cache_dir = tmp_path / "vectorstore"

    first = run_ingestion_pipeline(manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1")
    assert first.skipped is False

    manifest_path = cache_dir / MANIFEST_FILENAME
    index_json_path = cache_dir / "index.json"
    index_faiss_path = cache_dir / "index.faiss"
    mtimes_before = (
        manifest_path.stat().st_mtime_ns,
        index_json_path.stat().st_mtime_ns,
        index_faiss_path.stat().st_mtime_ns,
    )

    second = run_ingestion_pipeline(
        manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1"
    )
    assert second.skipped is True
    assert (
        manifest_path.stat().st_mtime_ns,
        index_json_path.stat().st_mtime_ns,
        index_faiss_path.stat().st_mtime_ns,
    ) == mtimes_before

    forced = run_ingestion_pipeline(
        manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1", force=True
    )
    assert forced.skipped is False


def test_corrupted_or_empty_pdf_fails_and_preserves_previous_index(tmp_path: Path) -> None:
    manuals_dir = tmp_path / "manuals"
    manuals_dir.mkdir()
    valid_pdf = manuals_dir / "manual_ok.pdf"
    valid_pdf.write_bytes(_minimal_pdf_bytes("Instrucoes validas de atendimento ao cliente e abertura de chamados."))
    cache_dir = tmp_path / "vectorstore"

    first = run_ingestion_pipeline(manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1")
    assert first.manifest is not None
    original_hash = first.manifest.manifest_hash

    # Introduce an empty PDF
    bad_pdf = manuals_dir / "empty.pdf"
    bad_pdf.write_bytes(b"")

    with pytest.raises(IngestionValidationError, match="vazio"):
        run_ingestion_pipeline(manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1")

    # Previous valid index and manifest must remain intact
    preserved = load_manifest(cache_dir / MANIFEST_FILENAME)
    assert preserved is not None
    assert preserved.manifest_hash == original_hash

    # Replace with corrupted bytes
    bad_pdf.write_bytes(b"%PDF-1.4\ncorrupted-bytes-not-a-valid-pdf")
    with pytest.raises(IngestionValidationError):
        run_ingestion_pipeline(manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1")

    preserved_after = load_manifest(cache_dir / MANIFEST_FILENAME)
    assert preserved_after is not None
    assert preserved_after.manifest_hash == original_hash


def test_validate_chunks_and_sanity_query_reject_invalid_inputs() -> None:
    with pytest.raises(IngestionValidationError, match="vazio"):
        validate_chunks([Document(page_content="   ", metadata={})])

    with pytest.raises(IngestionValidationError, match="mínimo"):
        validate_chunks([Document(page_content="curto", metadata={})], min_length=20)

    class _EmptySearchIndex:
        def search(self, query: str, k: int) -> list:
            return []

    with pytest.raises(IngestionValidationError, match="sanidade"):
        validate_index_sanity(
            _EmptySearchIndex(),
            [Document(page_content="Texto suficientemente longo para teste de sanidade.", metadata={})],
        )


def test_health_endpoint_exposes_manifest_without_internal_paths(tmp_path: Path) -> None:
    cache_dir = tmp_path / "vectorstore"
    manuals_dir = tmp_path / "manuals"
    manuals_dir.mkdir()
    (manuals_dir / "manual.pdf").write_bytes(
        _minimal_pdf_bytes("Guia de operacao offline do copiloto de suporte tecnico.")
    )
    result = run_ingestion_pipeline(manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1")
    assert result.manifest is not None

    class _FakeChat:
        llm_available = False
        index = result.index

    app = FastAPI()
    app.include_router(health_router)
    app.state.predictor = None
    app.state.chat_service = _FakeChat()

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["index_manifest_hash"] == result.manifest.manifest_hash
    assert payload["index_documents"] == 1
    assert payload["manual_chunks"] == result.index.chunk_count
    serialized = json.dumps(payload)
    assert str(tmp_path) not in serialized
    assert str(cache_dir) not in serialized


def test_load_manifest_returns_none_on_corrupted_or_incomplete_json(tmp_path: Path) -> None:
    corrupted = tmp_path / "corrupted.json"
    corrupted.write_text("{not-valid-json", encoding="utf-8")
    assert load_manifest(corrupted) is None

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text('{"manifest_version": "1.0"}', encoding="utf-8")
    assert load_manifest(incomplete) is None


def test_ingestion_rebuilds_when_chunk_size_or_model_changes(tmp_path: Path) -> None:
    manuals_dir = tmp_path / "manuals"
    manuals_dir.mkdir()
    (manuals_dir / "manual.pdf").write_bytes(
        _minimal_pdf_bytes("Procedimento de backup e restauracao do banco vetorial.")
    )
    cache_dir = tmp_path / "vectorstore"

    first = run_ingestion_pipeline(
        manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1", chunk_size=200
    )
    assert first.skipped is False

    rebuilt_chunk = run_ingestion_pipeline(
        manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v1", chunk_size=150
    )
    assert rebuilt_chunk.skipped is False

    rebuilt_model = run_ingestion_pipeline(
        manuals_dir, BagOfWordsEmbeddings(), cache_dir=cache_dir, model_name="fake-v2", chunk_size=150
    )
    assert rebuilt_model.skipped is False
