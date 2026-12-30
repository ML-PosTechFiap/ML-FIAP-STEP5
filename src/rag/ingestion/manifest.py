"""Manifest generation, persistence, and comparison for versioned RAG indices."""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


@dataclass(frozen=True)
class DocumentRecord:
    """Metadata and content hash for a single indexed PDF."""

    filename: str
    sha256: str
    pages: int


@dataclass(frozen=True)
class ChunkSizeStats:
    """Character-length distribution across all indexed chunks."""

    min: int
    mean: float
    max: int


@dataclass(frozen=True)
class IndexManifest:
    """Versioned manifest describing the exact inputs and stats of a built index."""

    manifest_version: str
    manifest_hash: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    document_count: int
    page_count: int
    chunk_count: int
    chunk_size_stats: ChunkSizeStats
    documents: list[DocumentRecord]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IndexManifest":
        return cls(
            manifest_version=str(data["manifest_version"]),
            manifest_hash=str(data["manifest_hash"]),
            embedding_model=str(data["embedding_model"]),
            chunk_size=int(data["chunk_size"]),
            chunk_overlap=int(data["chunk_overlap"]),
            document_count=int(data["document_count"]),
            page_count=int(data["page_count"]),
            chunk_count=int(data["chunk_count"]),
            chunk_size_stats=ChunkSizeStats(
                min=int(data["chunk_size_stats"]["min"]),
                mean=float(data["chunk_size_stats"]["mean"]),
                max=int(data["chunk_size_stats"]["max"]),
            ),
            documents=[
                DocumentRecord(
                    filename=str(doc["filename"]),
                    sha256=str(doc["sha256"]),
                    pages=int(doc["pages"]),
                )
                for doc in data["documents"]
            ],
            created_at=str(data["created_at"]),
        )


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_manifest_hash(
    pdf_hashes: list[tuple[str, str]],
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Compute deterministic 16-char hash over inputs and chunking/model config."""
    digest = hashlib.sha256(f"{embedding_model}|{chunk_size}|{chunk_overlap}".encode())
    for filename, file_hash in sorted(pdf_hashes):
        digest.update(filename.encode())
        digest.update(file_hash.encode())
    return digest.hexdigest()[:16]


def build_manifest(
    pdfs: list[Path],
    pages: list[Document],
    chunks: list[Document],
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> IndexManifest:
    """Build an IndexManifest from validated PDFs, extracted pages, and chunks."""
    pages_by_source: dict[str, int] = {}
    for page in pages:
        src = str(page.metadata.get("source", ""))
        pages_by_source[src] = pages_by_source.get(src, 0) + 1

    doc_records = [
        DocumentRecord(
            filename=pdf.name,
            sha256=sha256_file(pdf),
            pages=pages_by_source.get(pdf.name, 0),
        )
        for pdf in sorted(pdfs, key=lambda p: p.name)
    ]

    lengths = [len(chunk.page_content) for chunk in chunks]
    stats = ChunkSizeStats(
        min=min(lengths) if lengths else 0,
        mean=round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
        max=max(lengths) if lengths else 0,
    )

    m_hash = compute_manifest_hash(
        [(d.filename, d.sha256) for d in doc_records],
        embedding_model,
        chunk_size,
        chunk_overlap,
    )

    return IndexManifest(
        manifest_version="1.0",
        manifest_hash=m_hash,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        document_count=len(doc_records),
        page_count=len(pages),
        chunk_count=len(chunks),
        chunk_size_stats=stats,
        documents=doc_records,
        created_at=datetime.now(UTC).isoformat(),
    )


def save_manifest(path: Path, manifest: IndexManifest) -> None:
    """Persist manifest as formatted JSON."""
    path.write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> IndexManifest | None:
    """Load manifest from JSON if it exists and is valid, else return None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return IndexManifest.from_dict(data)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def manifest_matches(
    manifest: IndexManifest | None,
    manuals_dir: Path,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> bool:
    """Return True if an existing manifest matches current PDFs and parameters."""
    if manifest is None:
        return False
    pdfs = sorted(manuals_dir.glob("*.pdf"))
    if not pdfs:
        return False
    current_hashes = [(pdf.name, sha256_file(pdf)) for pdf in pdfs]
    expected_hash = compute_manifest_hash(current_hashes, embedding_model, chunk_size, chunk_overlap)
    return (
        manifest.manifest_hash == expected_hash
        and manifest.embedding_model == embedding_model
        and manifest.chunk_size == chunk_size
        and manifest.chunk_overlap == chunk_overlap
        and [(d.filename, d.sha256) for d in manifest.documents] == current_hashes
    )
