"""Quality validation gates for PDFs, chunks, and post-indexing sanity checks."""

from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

from src.rag.ingestion.loader import load_pdf


class IngestionValidationError(ValueError):
    """Raised when an input PDF, chunk, or built index fails quality validation."""


class _SearchableIndex(Protocol):
    def search(self, query: str, k: int) -> list: ...


def validate_pdf(path: Path) -> list[Document]:
    """Validate that a PDF file is non-empty, readable, and yields at least one text page."""
    if not path.exists() or not path.is_file():
        raise IngestionValidationError(f"PDF não encontrado: {path.name}")
    if path.stat().st_size == 0:
        raise IngestionValidationError(f"PDF vazio: {path.name}")
    try:
        pages = load_pdf(path)
    except Exception as exc:
        raise IngestionValidationError(f"PDF corrompido ou ilegível ({path.name}): {exc}") from exc
    if not pages:
        raise IngestionValidationError(f"PDF sem texto extraível: {path.name}")
    return pages


def validate_chunks(chunks: list[Document], min_length: int = 20) -> None:
    """Validate that chunks are non-empty and meet minimum character length."""
    if not chunks:
        raise IngestionValidationError("Nenhum chunk gerado a partir dos manuais.")
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            raise IngestionValidationError(f"Chunk {idx} está vazio.")
        if len(text) < min_length:
            raise IngestionValidationError(
                f"Chunk {idx} abaixo do tamanho mínimo ({len(text)} < {min_length} caracteres)."
            )


def validate_index_sanity(index: _SearchableIndex, chunks: list[Document]) -> None:
    """Run a post-indexing sanity query against the newly built index before publishing."""
    if not chunks:
        raise IngestionValidationError("Índice sem chunks para verificação de sanidade.")
    sample_words = [w for w in chunks[0].page_content.split() if len(w) >= 3][:4]
    query = " ".join(sample_words) if sample_words else chunks[0].page_content[:32]
    hits = index.search(query, k=1)
    if not hits or not hits[0].document.page_content.strip():
        raise IngestionValidationError("Query de sanidade pós-indexação não retornou resultados válidos.")
