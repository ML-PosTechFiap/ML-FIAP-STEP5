"""Local sentence embeddings as a scikit-learn step (the same model the RAG uses, no network at run time).

The step keeps only the model NAME in the pickle; the model itself is loaded on first use and shared by every
instance of the process. Vectors are cached by text, so cross-validation (which fits the same pipeline several
times over the same texts) embeds each ticket once.
"""

import threading

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import EMBEDDING_MODEL

_MODELS: dict[str, object] = {}
_MODELS_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], np.ndarray] = {}
CACHE_LIMIT = 50_000  # texts kept in memory (about 75 MB at 384 floats); the API embeds one text per request


def _model(name: str):
    with _MODELS_LOCK:  # two API threads must not load the weights twice on the first requests
        if name not in _MODELS:
            from sentence_transformers import SentenceTransformer

            _MODELS[name] = SentenceTransformer(name, device="cpu")
        return _MODELS[name]


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Texts (a pandas Series or a list) → L2-normalized float32 matrix, like src.rag.retrieval.local_embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    def fit(self, X, y=None):  # noqa: N803 (scikit-learn naming)
        return self

    def transform(self, X):  # noqa: N803
        texts = [str(text) for text in (X.iloc[:, 0] if hasattr(X, "iloc") and X.ndim == 2 else X)]
        fresh: dict[str, np.ndarray] = {}
        missing = [text for text in dict.fromkeys(texts) if (self.model_name, text) not in _CACHE]
        if missing:
            vectors = _model(self.model_name).encode(
                missing, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
            )
            for text, vector in zip(missing, vectors, strict=True):
                fresh[text] = np.asarray(vector, dtype=np.float32)
                if len(texts) > 1 and len(_CACHE) < CACHE_LIMIT:  # a single text (the API) is never kept
                    _CACHE[(self.model_name, text)] = fresh[text]
        return np.vstack([fresh[text] if text in fresh else _CACHE[(self.model_name, text)] for text in texts])
