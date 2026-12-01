"""FAISS index (in memory) over the manual chunks, with optional save/load in models/vectorstore.

Embeddings are L2-normalized and the index uses inner product, so the score of a hit is its cosine similarity
(higher is better, about -1..1) — the value the relevance guardrail compares with its threshold.
"""

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

from src.rag.chunking.splitter import split_documents
from src.rag.ingestion.loader import load_manuals


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float

    @property
    def page(self) -> int:
        return int(self.document.metadata.get("page", 0))

    @property
    def source(self) -> str:
        return str(self.document.metadata.get("source", ""))


def local_embeddings(model_name: str) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name, model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True}
    )


def build_index(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    return FAISS.from_documents(chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


def fingerprint(manuals_dir: Path, model_name: str, chunk_size: int, chunk_overlap: int) -> str:
    """Changes when a manual, the embedding model or the chunking changes: then the saved index is rebuilt."""
    digest = hashlib.sha256(f"{model_name}|{chunk_size}|{chunk_overlap}".encode())
    for pdf in sorted(manuals_dir.glob("*.pdf")):
        digest.update(pdf.name.encode())
        digest.update(hashlib.sha256(pdf.read_bytes()).digest())
    return digest.hexdigest()[:16]


class ManualIndex:
    """Builds (or loads) the FAISS index of every PDF in a folder and answers similarity searches."""

    def __init__(self, store: FAISS, chunk_count: int, fingerprint_value: str = ""):
        self.store = store
        self.chunk_count = chunk_count
        self.fingerprint = fingerprint_value

    @classmethod
    def from_folder(
        cls,
        manuals_dir: Path,
        embeddings: Embeddings,
        chunk_size: int,
        chunk_overlap: int,
        cache_dir: Path | None = None,
        model_name: str = "",
    ) -> "ManualIndex":
        key = fingerprint(manuals_dir, model_name, chunk_size, chunk_overlap)
        meta_file = cache_dir / "index.json" if cache_dir else None
        if meta_file and meta_file.exists() and json.loads(meta_file.read_text()).get("fingerprint") == key:
            # Our own file, written below: FAISS keeps the docstore as a pickle, so loading needs this opt-in.
            store = FAISS.load_local(str(cache_dir), embeddings, allow_dangerous_deserialization=True)
            return cls(store, store.index.ntotal, key)
        chunks = split_documents(load_manuals(manuals_dir), chunk_size, chunk_overlap)
        store = build_index(chunks, embeddings)
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            store.save_local(str(cache_dir))
            meta_file.write_text(json.dumps({"fingerprint": key, "chunks": len(chunks), "model": model_name}))
        return cls(store, len(chunks), key)

    def search(self, query: str, k: int) -> list[Hit]:
        return [Hit(doc, float(score)) for doc, score in self.store.similarity_search_with_score(query, k=k)]
