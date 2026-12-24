"""The external evaluation set (data/eval/triage_external.json): tickets written outside the dataset.

Accepted shape: a JSON list, or an object with the list in `items` (as the committed file has), of objects with the
ticket text in `text` (or `subject` + `body`) and the queue in `queue` (or `label` / `category`). It is used ONLY for
the final measurement: never to fit, calibrate, choose a threshold or pick the champion. A missing file is not an
error: the report says it is unavailable."""

import json
from pathlib import Path

import numpy as np

from src.ml.preprocessing.text import clean_text
from src.ml.training.dedup import EXTERNAL_MAX_SIMILARITY, nearest_similarity, text_hash

EXTERNAL_PATH = Path(__file__).resolve().parents[3] / "data" / "eval" / "triage_external.json"
TEXT_KEYS, LABEL_KEYS = ("text", "ticket", "body"), ("queue", "label", "category")


def _first(item: dict, keys) -> str:
    return next((str(item[key]) for key in keys if item.get(key)), "")


def load_external(path: Path = EXTERNAL_PATH, labels: list[str] | None = None) -> dict | None:
    """{"texts": [cleaned], "labels": [...], "n_invalid": int}, or None when the file is missing or unreadable."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict):
        raw = raw.get("items")
    if not isinstance(raw, list):
        return None
    texts, queues, invalid = [], [], 0
    for item in raw:
        if not isinstance(item, dict):
            invalid += 1
            continue
        text = _first(item, ("text", "ticket")) or " ".join(
            part for part in (_first(item, ("subject",)), _first(item, ("body",))) if part
        )
        label = _first(item, LABEL_KEYS)
        cleaned = clean_text(text) if text else ""
        if not cleaned or not label or (labels is not None and label not in labels):
            invalid += 1
            continue
        texts.append(cleaned)
        queues.append(label)
    return {"texts": texts, "labels": queues, "n_invalid": invalid}


def overlap_with_train(
    texts: list[str],
    vectors: np.ndarray,
    train_texts,
    train_vectors: np.ndarray,
    max_similarity=EXTERNAL_MAX_SIMILARITY,
) -> dict:
    """Which external tickets are NOT independent of the training data: same text hash, or cosine >= max_similarity to
    a train ticket. `keep` is the boolean mask of the independent ones."""
    train_hashes = {text_hash(text) for text in train_texts}
    same_hash = np.array([text_hash(text) in train_hashes for text in texts], dtype=bool)
    nearest = nearest_similarity(vectors, train_vectors) if len(texts) else np.zeros(0)
    too_close = nearest >= max_similarity
    return {
        "keep": ~(same_hash | too_close),
        "same_hash": int(same_hash.sum()),
        "too_similar": int(too_close.sum()),
        "max_similarity": round(float(nearest.max()), 4) if len(nearest) else 0.0,
        "threshold": max_similarity,
    }
