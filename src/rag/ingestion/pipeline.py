"""Idempotent, validated, and atomic RAG ingestion pipeline."""

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, MMR_FETCH_K, MMR_LAMBDA
from src.rag.chunking.splitter import split_documents
from src.rag.ingestion.manifest import (
    IndexManifest,
    build_manifest,
    load_manifest,
    manifest_matches,
    save_manifest,
)
from src.rag.ingestion.validator import (
    IngestionValidationError,
    validate_chunks,
    validate_index_sanity,
    validate_pdf,
)
from src.rag.retrieval.vectorstore import ManualIndex, build_index

MANIFEST_FILENAME = "index_manifest.json"


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of running the RAG ingestion pipeline."""

    index: ManualIndex
    manifest: IndexManifest | None
    skipped: bool


def _atomic_swap_dir(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace target_dir with staging_dir, preserving target_dir on failure."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        os.replace(staging_dir, target_dir)
        return

    backup_dir = target_dir.parent / f".{target_dir.name}.backup.{uuid.uuid4().hex[:8]}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)


def run_ingestion_pipeline(
    manuals_dir: Path,
    embeddings: Embeddings,
    cache_dir: Path | None = None,
    model_name: str = EMBEDDING_MODEL,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    hybrid: bool = True,
    mmr_lambda: float | None = MMR_LAMBDA,
    mmr_fetch_k: int = MMR_FETCH_K,
    force: bool = False,
    min_chunk_length: int = 20,
) -> IngestionResult:
    """Run validated, idempotent, and atomic PDF ingestion and indexing."""
    if cache_dir is not None and not force:
        existing_manifest = load_manifest(cache_dir / MANIFEST_FILENAME)
        if manifest_matches(existing_manifest, manuals_dir, model_name, chunk_size, chunk_overlap):
            index_json = cache_dir / "index.json"
            if index_json.exists() and (cache_dir / "index.faiss").exists():
                index = ManualIndex.from_folder(
                    manuals_dir,
                    embeddings,
                    chunk_size,
                    chunk_overlap,
                    cache_dir=cache_dir,
                    model_name=model_name,
                    hybrid=hybrid,
                    mmr_lambda=mmr_lambda,
                    mmr_fetch_k=mmr_fetch_k,
                )
                return IngestionResult(index=index, manifest=existing_manifest, skipped=True)

    pdfs = sorted(manuals_dir.glob("*.pdf"))
    if not pdfs:
        raise IngestionValidationError(f"Nenhum PDF encontrado em {manuals_dir}.")

    pages = [page for pdf in pdfs for page in validate_pdf(pdf)]
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    validate_chunks(chunks, min_length=min_chunk_length)

    manifest = build_manifest(pdfs, pages, chunks, model_name, chunk_size, chunk_overlap)
    store = build_index(chunks, embeddings)
    index = ManualIndex(
        store,
        len(chunks),
        manifest.manifest_hash,
        embeddings,
        hybrid=hybrid,
        mmr_lambda=mmr_lambda,
        mmr_fetch_k=mmr_fetch_k,
        document_count=manifest.document_count,
    )
    validate_index_sanity(index, chunks)

    if cache_dir is not None:
        staging_dir = cache_dir.parent / f".{cache_dir.name}.staging.{uuid.uuid4().hex[:8]}"
        try:
            staging_dir.mkdir(parents=True, exist_ok=True)
            store.save_local(str(staging_dir))
            (staging_dir / "index.json").write_text(
                json.dumps(
                    {
                        "fingerprint": manifest.manifest_hash,
                        "chunks": len(chunks),
                        "model": model_name,
                    }
                ),
                encoding="utf-8",
            )
            save_manifest(staging_dir / MANIFEST_FILENAME, manifest)
            _atomic_swap_dir(staging_dir, cache_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    return IngestionResult(index=index, manifest=manifest, skipped=False)
