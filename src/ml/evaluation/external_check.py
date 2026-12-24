"""Checks of the external triage evaluation set (data/eval/triage_external.json).

The set only measures generalization if it shares nothing with the training data. This module fails when:
  * there are fewer than MIN_ITEMS items, a queue of the training set is missing, or a queue has too few items;
  * an item has the same hash of cleaned text as a ticket in data/processed (exact copy);
  * an item has cosine similarity >= SIMILARITY_LIMIT with any training ticket (near copy), using the local
    sentence embeddings (the same model as the classifier; offline, no API).
"""

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT
from src.ml.preprocessing.text import clean_text, ticket_text

EXTERNAL_FILE = ROOT / "data" / "eval" / "triage_external.json"
MIN_ITEMS = 150
MAX_ITEMS = 200
MIN_PER_QUEUE = 12
SIMILARITY_LIMIT = 0.95
DOUBLE_REVIEW_SIZE = 30
DOUBLE_REVIEW_PER_QUEUE = 3
MAX_BYTES = 1_000_000

Embedder = Callable[[Sequence[str]], np.ndarray]


def load_items(path: Path = EXTERNAL_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def item_text(item: dict) -> str:
    """The text the API would receive: subject and body in one free text."""
    return ticket_text(item.get("subject"), item.get("body"))


def text_hash(cleaned: str) -> str:
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def default_embedder(model_name: str | None = None) -> Embedder:
    """The classifier's local embedder; it never reaches the network (the weights come from the local cache)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from src.ml.training.embeddings import SentenceEmbedder

    embedder = SentenceEmbedder(model_name) if model_name else SentenceEmbedder()
    return lambda texts: embedder.transform(list(texts))


def _valid_items(items: list[dict], report: "ExternalReport") -> list[dict]:
    """Keeps the items with an id, a queue and some text; lists the others as errors."""
    valid = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            report.errors.append(f"item #{index}: not an object")
            continue
        label = item.get("id") if isinstance(item.get("id"), str) and item.get("id") else f"#{index}"
        problems = [name for name in ("id", "queue") if not (isinstance(item.get(name), str) and item[name].strip())]
        texts = [item.get(name) for name in ("subject", "body")]
        if not any(isinstance(text, str) and text.strip() for text in texts):
            problems.append("subject/body")
        if problems:
            report.errors.append(f"item {label}: missing or empty required field(s): {', '.join(problems)}")
        else:
            valid.append(item)
    return valid


@dataclass
class ExternalReport:
    errors: list[str] = field(default_factory=list)
    per_queue: dict[str, int] = field(default_factory=dict)
    items: int = 0
    max_similarity: float = 0.0
    most_similar: str = ""
    double_review: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def check_external(
    items: list[dict],
    train: pd.DataFrame,
    embed: Embedder | None = None,
    *,
    min_items: int = MIN_ITEMS,
    min_per_queue: int = MIN_PER_QUEUE,
    limit: float = SIMILARITY_LIMIT,
    file_size: int | None = None,
) -> ExternalReport:
    """Runs every check; the report lists all the problems, not only the first one."""
    report = ExternalReport(items=len(items))
    queues = sorted(train["label"].unique())
    items = _valid_items(items, report)  # an item without a required field is an error in the report, not a KeyError
    report.per_queue = dict(Counter(item["queue"] for item in items))

    if len(items) < min_items:
        report.errors.append(f"only {len(items)} items; at least {min_items} are required")
    if len(items) > MAX_ITEMS:
        report.errors.append(f"{len(items)} items; the set is capped at {MAX_ITEMS}")
    if file_size is not None and file_size >= MAX_BYTES:
        report.errors.append(f"file has {file_size} bytes; it must be smaller than {MAX_BYTES}")
    for queue in queues:
        count = report.per_queue.get(queue, 0)
        if count == 0:
            report.errors.append(f"queue missing: {queue}")
        elif count < min_per_queue:
            report.errors.append(f"queue {queue} has {count} items; at least {min_per_queue} are required")
    for queue in sorted(set(report.per_queue) - set(queues)):
        report.errors.append(f"unknown queue (not in the training data): {queue}")

    ids = Counter(item["id"] for item in items)
    report.errors += [f"duplicate id: {key}" for key, n in ids.items() if n > 1]
    report.double_review = sum(1 for item in items if item.get("double_review"))
    if report.double_review != DOUBLE_REVIEW_SIZE:
        report.errors.append(f"{report.double_review} items marked for double review; expected {DOUBLE_REVIEW_SIZE}")
    marked = Counter(item["queue"] for item in items if item.get("double_review"))
    for queue in queues:
        if marked.get(queue, 0) != DOUBLE_REVIEW_PER_QUEUE:
            report.errors.append(
                f"queue {queue} has {marked.get(queue, 0)} items marked for double review; "
                f"expected {DOUBLE_REVIEW_PER_QUEUE}"
            )

    cleaned = [clean_text(item_text(item)) for item in items]
    report.errors += [
        f"item {item['id']}: text is empty after cleaning"
        for item, text in zip(items, cleaned, strict=True)
        if not text
    ]
    own = Counter(text_hash(text) for text in cleaned)
    report.errors += [
        f"item {item['id']}: same cleaned text as another external item"
        for item, text in zip(items, cleaned, strict=True)
        if own[text_hash(text)] > 1
    ]
    train_hashes = {text_hash(str(text)): index for index, text in enumerate(train["clean_text"])}
    for item, text in zip(items, cleaned, strict=True):
        if text_hash(text) in train_hashes:
            report.errors.append(
                f"item {item['id']}: same text hash as training ticket #{train_hashes[text_hash(text)]}"
            )

    if items and embed is not None:
        item_vectors = np.asarray(embed(cleaned), dtype=np.float32)
        train_vectors = np.asarray(embed(list(train["clean_text"].astype(str))), dtype=np.float32)
        similarity = item_vectors @ train_vectors.T  # vectors are L2-normalized, so this is the cosine
        best = similarity.max(axis=1)
        top = int(best.argmax())
        report.max_similarity = float(best[top])
        report.most_similar = items[top]["id"]
        for item, value in zip(items, best, strict=True):
            if value >= limit:
                report.errors.append(f"item {item['id']}: similarity {value:.3f} >= {limit} with the training set")
    return report
