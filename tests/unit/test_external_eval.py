"""The external evaluation set and its leakage checks (offline; the full similarity run is opt-in)."""

import os
import re
import zlib

import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_CSV
from src.ml.evaluation.external_check import (
    EXTERNAL_FILE,
    MAX_BYTES,
    check_external,
    default_embedder,
    item_text,
    load_items,
)
from src.ml.preprocessing.text import clean_text

QUEUES = [
    "Billing and Payments",
    "Customer Service",
    "General Inquiry",
    "Human Resources",
    "IT Support",
    "Product Support",
    "Returns and Exchanges",
    "Sales and Pre-Sales",
    "Service Outages and Maintenance",
    "Technical Support",
]
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]


def fake_embed(texts):
    """Bag of words hashed into 64 dimensions, L2-normalized: the same words give the same direction."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.split():
            out[row, zlib.crc32(word.encode()) % 64] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def make_train() -> pd.DataFrame:
    rows = [(f"train ticket {q} number {i} about topic{i}", q) for q in QUEUES for i in range(5)]
    frame = pd.DataFrame(rows, columns=["text", "label"])
    frame["clean_text"] = frame["text"].map(clean_text)
    return frame


def make_items(per_queue: int = 15) -> list[dict]:
    items = []
    for q_index, queue in enumerate(QUEUES):
        for i in range(per_queue):
            words = " ".join(WORDS[(q_index + i * 3 + k) % 12] + str(i * 7 + q_index) for k in range(4))
            items.append(
                {
                    "id": f"t-{q_index}-{i}",
                    "queue": queue,
                    "subject": f"subject {queue} {i}",
                    "body": f"body {words} {i}",
                    "double_review": i < 3,
                }
            )
    return items


def test_clean_set_passes():
    report = check_external(make_items(), make_train(), fake_embed)
    assert report.ok, report.errors
    assert report.items == 150


def test_fails_with_fewer_than_150_items():
    report = check_external(make_items(14), make_train(), fake_embed)
    assert any("only 140 items" in error for error in report.errors)


def test_fails_when_a_queue_is_missing_or_too_small():
    items = [item for item in make_items() if item["queue"] != "Human Resources"]
    assert any(
        "queue missing: Human Resources" in error for error in check_external(items, make_train(), fake_embed).errors
    )
    all_items = make_items()
    few = [item for item in all_items if item["queue"] != "IT Support"] + [
        item for item in all_items if item["queue"] == "IT Support"
    ][:11]
    assert any("IT Support has 11 items" in error for error in check_external(few, make_train(), fake_embed).errors)


def test_fails_on_the_same_cleaned_text_as_the_training_set():
    train = make_train()
    items = make_items()
    items[5]["subject"], items[5]["body"] = (
        "TRAIN ticket Billing and Payments, number 2",
        "about topic2!!",
    )  # same after cleaning
    report = check_external(items, train, fake_embed)
    assert any("t-0-5" in error and "same text hash" in error for error in report.errors), report.errors


def test_fails_when_an_item_is_too_similar_to_a_training_ticket():
    train = make_train()
    items = make_items()
    items[9]["subject"], items[9]["body"] = "train ticket Billing and Payments number 2 about topic2 extra", ""
    report = check_external(items, train, fake_embed, limit=0.9)
    assert any("t-0-9" in error and "similarity" in error for error in report.errors), report.errors
    assert report.max_similarity >= 0.9


def test_fails_on_duplicates_inside_the_set_and_wrong_review_sample():
    items = make_items()
    items[1] = dict(items[0], id="t-dup")
    items[2]["double_review"] = False
    report = check_external(items, make_train(), fake_embed)
    assert any("same cleaned text as another external item" in error for error in report.errors)
    assert any("marked for double review" in error for error in report.errors)


def test_an_item_without_required_fields_is_an_error_not_a_key_error():
    items = make_items()
    del items[0]["queue"]
    del items[1]["id"]
    items[2]["subject"], items[2]["body"] = "", "   "
    items[3] = "not an object"
    report = check_external(items, make_train(), fake_embed)
    text = "\n".join(report.errors)
    assert "item t-0-0: missing or empty required field(s): queue" in text
    assert "item #1: missing or empty required field(s): id" in text
    assert "item t-0-2: missing or empty required field(s): subject/body" in text
    assert "item #3: not an object" in text
    assert any("only 146 items" in error for error in report.errors)


def test_double_review_must_be_three_per_queue_not_only_thirty_in_total():
    items = make_items()
    items[0]["double_review"] = False  # one queue loses a mark ...
    items[18]["double_review"] = True  # ... and another one gets a fourth: the total is still 30
    for item in items:
        item.setdefault("double_review", False)
    assert sum(item["double_review"] for item in items) == 30
    errors = check_external(items, make_train(), fake_embed).errors
    assert any("Billing and Payments has 2 items marked for double review" in error for error in errors)
    assert any("Customer Service has 4 items marked for double review" in error for error in errors)


def test_a_text_that_is_empty_after_cleaning_is_refused():
    items = make_items()
    items[4]["subject"], items[4]["body"] = "!!!", "???  ..."
    report = check_external(items, make_train(), fake_embed)
    assert any("t-0-4" in error and "empty after cleaning" in error for error in report.errors), report.errors


def test_fails_when_the_file_is_too_big():
    report = check_external(make_items(), make_train(), fake_embed, file_size=MAX_BYTES)
    assert any("smaller than" in error for error in report.errors)


# --- the real file -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def items():
    return load_items()


def test_real_file_shape(items):
    assert 150 <= len(items) <= 200
    assert EXTERNAL_FILE.stat().st_size < MAX_BYTES
    counts = pd.Series([item["queue"] for item in items]).value_counts()
    assert sorted(counts.index) == QUEUES
    assert counts.min() >= 12
    assert sum(1 for item in items if item["double_review"]) == 30
    assert len({item["id"] for item in items}) == len(items)


def test_real_file_has_no_personal_data_and_varied_styles(items):
    for item in items:
        text = item_text(item)
        assert not re.search(r"@|https?://|www\.|\b\d{9,}\b", text), item["id"]
        assert 10 <= len(clean_text(text)) <= 1000, item["id"]  # the API accepts up to 1000 characters
    assert len({item["style"] for item in items}) >= 6


@pytest.mark.skipif(not PROCESSED_CSV.exists(), reason="needs data/processed (not versioned)")
def test_real_file_has_no_copy_of_the_training_set(items):
    """Exact copies only (fast). The embedding similarity runs with EXTERNAL_EVAL_FULL=1 or the script."""
    report = check_external(items, pd.read_csv(PROCESSED_CSV), None, file_size=EXTERNAL_FILE.stat().st_size)
    assert report.ok, report.errors


@pytest.mark.skipif(
    not (PROCESSED_CSV.exists() and os.getenv("EXTERNAL_EVAL_FULL") == "1"),
    reason="opt-in: embeds ~12k training tickets (~1 min)",
)
def test_real_file_is_not_near_the_training_set(items):
    report = check_external(
        items, pd.read_csv(PROCESSED_CSV), default_embedder(), file_size=EXTERNAL_FILE.stat().st_size
    )
    assert report.ok, report.errors
    assert report.max_similarity < 0.95
