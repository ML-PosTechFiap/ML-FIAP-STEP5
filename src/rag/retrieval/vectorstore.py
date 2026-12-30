"""FAISS index (in memory) over the manual chunks, with optional save/load in models/vectorstore.

Embeddings are L2-normalized and the index uses inner product, so the score of a hit is its cosine similarity
(higher is better, about -1..1).

With embeddings available the index is hybrid: chunks are ranked by reciprocal rank fusion of the dense cosine and
BM25 (exact words and codes), and every hit also carries its evidence — the best sentence of the chunk for the
question (src/rag/evidence.py) — which is what the relevance guardrail compares with its threshold. Without
embeddings (or with hybrid=False) it is the plain dense index.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

from src.config import MMR_FETCH_K, MMR_LAMBDA
from src.guardrails.scope import manual_vocabulary
from src.rag.chunking.splitter import split_documents
from src.rag.evidence import evidence_score, expand_query, identifiers, stems
from src.rag.ingestion.loader import load_manuals
from src.rag.ingestion.manifest import compute_manifest_hash, load_manifest, sha256_file
from src.rag.retrieval.fusion import FusedChunk
from src.rag.retrieval.lexical import Bm25Index, reciprocal_rank_fusion
from src.rag.retrieval.mmr import mmr_select
from src.rag.text_units import split_units


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float  # cosine similarity of the chunk
    evidence: float | None = None  # best sentence of the chunk (cosine + word coverage); None without embeddings

    @property
    def relevance(self) -> float:
        """The value the relevance guardrail compares with its threshold."""
        return self.score if self.evidence is None else self.evidence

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
    pdf_hashes = [(pdf.name, sha256_file(pdf)) for pdf in sorted(manuals_dir.glob("*.pdf"))]
    return compute_manifest_hash(pdf_hashes, model_name, chunk_size, chunk_overlap)


class ManualIndex:
    """Builds (or loads) the FAISS index of every PDF in a folder and answers similarity searches."""

    def __init__(
        self,
        store: FAISS,
        chunk_count: int,
        fingerprint_value: str = "",
        embeddings: Embeddings | None = None,
        hybrid: bool = True,
        mmr_lambda: float | None = None,
        mmr_fetch_k: int = 12,
        document_count: int | None = None,
    ):
        if mmr_lambda is not None and not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be in [0, 1] or None")
        if mmr_fetch_k <= 0:
            raise ValueError("mmr_fetch_k must be positive")
        self.mmr_lambda = mmr_lambda  # None (default): no diversification, behaviour unchanged
        self.mmr_fetch_k = mmr_fetch_k
        self.store = store
        self.chunk_count = chunk_count
        self.fingerprint = fingerprint_value
        self.document_count = document_count
        self.embeddings = embeddings
        self.hybrid = hybrid
        if embeddings is not None:
            self._prepare_sentences(embeddings)

    @property
    def vocabulary(self) -> frozenset[str]:
        """Lower-case words of the indexed manuals, for the product-scope guardrail."""
        if not hasattr(self, "_vocabulary"):
            self._vocabulary = manual_vocabulary(
                self.store.docstore.search(self.store.index_to_docstore_id[position]).page_content
                for position in range(self.chunk_count)
            )
        return self._vocabulary

    def _prepare_sentences(self, embeddings: Embeddings) -> None:
        """Embeds every sentence of every chunk once, and builds BM25 over the chunks."""
        documents = [self.store.docstore.search(self.store.index_to_docstore_id[i]) for i in range(self.chunk_count)]
        if [document.metadata.get("chunk_id") for document in documents] != list(range(self.chunk_count)):
            raise ValueError("The index chunks must carry chunk_id 0..n-1 in index order (see split_documents).")
        self._chunk_texts = [document.page_content for document in documents]
        sentences = [[unit.text for unit in split_units(text)] for text in self._chunk_texts]
        unique = sorted({text for chunk in sentences for text in chunk})
        vectors = np.array(embeddings.embed_documents(unique), dtype=float).reshape(len(unique), -1)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
        by_text = dict(zip(unique, vectors, strict=True))
        self._sentences = [[(text, by_text[text]) for text in chunk] for chunk in sentences]
        self._bm25 = Bm25Index(self._chunk_texts)

    @classmethod
    def from_folder(
        cls,
        manuals_dir: Path,
        embeddings: Embeddings,
        chunk_size: int,
        chunk_overlap: int,
        cache_dir: Path | None = None,
        model_name: str = "",
        hybrid: bool = True,
        mmr_lambda: float | None = MMR_LAMBDA,
        mmr_fetch_k: int = MMR_FETCH_K,
    ) -> "ManualIndex":
        key = fingerprint(manuals_dir, model_name, chunk_size, chunk_overlap)
        meta_file = cache_dir / "index.json" if cache_dir else None
        if meta_file and meta_file.exists() and json.loads(meta_file.read_text()).get("fingerprint") == key:
            # Our own file, written below: FAISS keeps the docstore as a pickle, so loading needs this opt-in.
            store = FAISS.load_local(str(cache_dir), embeddings, allow_dangerous_deserialization=True)
            manifest = load_manifest(cache_dir / "index_manifest.json")
            doc_count = manifest.document_count if manifest else len(list(manuals_dir.glob("*.pdf")))
            return cls(
                store, store.index.ntotal, key, embeddings, hybrid, mmr_lambda, mmr_fetch_k, document_count=doc_count
            )
        chunks = split_documents(load_manuals(manuals_dir), chunk_size, chunk_overlap)
        store = build_index(chunks, embeddings)
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            store.save_local(str(cache_dir))
            meta_file.write_text(json.dumps({"fingerprint": key, "chunks": len(chunks), "model": model_name}))
        doc_count = len(list(manuals_dir.glob("*.pdf")))
        return cls(store, len(chunks), key, embeddings, hybrid, mmr_lambda, mmr_fetch_k, document_count=doc_count)

    def search(self, query: str, k: int) -> list[Hit]:
        if self.embeddings is None:
            return [Hit(doc, float(score)) for doc, score in self.store.similarity_search_with_score(query, k=k)]
        query_vector = np.array(self.embeddings.embed_query(expand_query(query)), dtype=float)
        query_vector /= max(float(np.linalg.norm(query_vector)), 1e-12)
        ranked = self.store.similarity_search_with_score_by_vector(list(query_vector), k=self.chunk_count)
        cosine = np.zeros(self.chunk_count)
        documents: list[Document | None] = [None] * self.chunk_count
        for document, score in ranked:
            position = int(document.metadata["chunk_id"])
            cosine[position], documents[position] = float(score), document
        order = list(np.argsort(-cosine, kind="stable"))
        fused = None
        if self.hybrid:
            fused = reciprocal_rank_fusion([cosine, self._bm25.scores(query)])
            order = sorted(order, key=lambda position: (-fused[position], -cosine[position]))
        if self.mmr_lambda is not None:
            order = self._diversify(order, fused if self.hybrid else cosine, k)
        question_stems, question_ids = frozenset(stems(query)), identifiers(query)
        hits = []
        for position in order[:k]:
            best = max(
                (
                    evidence_score(
                        float(vector @ query_vector), question_stems, text, question_identifiers=question_ids
                    )
                    for text, vector in self._sentences[position]
                ),
                default=float(cosine[position]),
            )
            hits.append(Hit(documents[position], float(cosine[position]), best))
        return hits

    def _diversify(self, order: list[int], relevance: np.ndarray, k: int) -> list[int]:
        """MMR over the first mmr_fetch_k (at least k) candidates; the best chunk stays first."""
        pool = order[: max(self.mmr_fetch_k, k)]
        # chunk_id carries the original rank, so exact score ties keep the order of the plain retrieval.
        chunks = [
            FusedChunk(
                doc_id="manual",
                chunk_id=f"{rank:06d}",
                text=self._chunk_texts[position],
                rrf_score=max(float(relevance[position]), 0.0),
            )
            for rank, position in enumerate(pool)
        ]
        return [pool[int(c.chunk_id)] for c in mmr_select(chunks, top_k=k, lambda_=self.mmr_lambda)]
