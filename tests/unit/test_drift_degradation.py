"""Degradation functions and sampling: reproducible, each one changes what it promises (synthetic data, no network)."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift.degradation import (
    NEW_PRODUCT_SENTENCES,
    DegradationConfig,
    add_noise,
    degrade,
    inject_new_vocabulary,
    replace_with_foreign,
    shift_label_distribution,
    truncate_texts,
)
from src.monitoring.drift.sampling import disjoint_samples

LABELS = ["Billing", "Technical", "Outage"]
WORDS = {
    "Billing": ["invoice", "charge", "refund", "payment", "card", "billed", "subscription"],
    "Technical": ["router", "firmware", "error", "reset", "connection", "driver", "crash"],
    "Outage": ["outage", "down", "maintenance", "unavailable", "service", "incident", "restore"],
}
CONFIG = DegradationConfig(surge_label="Outage")  # the synthetic data has its own labels
COMMON = ["my", "the", "is", "not", "working", "please", "help", "with", "after", "since", "again"]


def make_tickets(n: int, seed: int = 0, labels=LABELS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = labels[i % len(labels)]
        words = list(rng.choice(WORDS[label], 6)) + list(rng.choice(COMMON, 8))
        rng.shuffle(words)
        rows.append({"text": " ".join(words).capitalize() + ".", "label": label})
    return pd.DataFrame(rows)


@pytest.fixture
def tickets():
    return make_tickets(300)


@pytest.fixture
def german():
    return pd.DataFrame(
        {"text": ["Mein Router funktioniert nicht mehr seit dem Update."] * 20, "label": ["Technical"] * 20}
    )


def test_surge_makes_the_label_the_requested_share(tickets):
    out = shift_label_distribution(tickets, "Outage", 0.6, np.random.default_rng(1))
    assert len(out) == len(tickets)
    assert 0.5 < (out["label"] == "Outage").mean() < 0.7


def test_surge_requires_the_label_to_exist(tickets):
    with pytest.raises(ValueError):
        shift_label_distribution(tickets, "Nope", 0.5, np.random.default_rng(1))


def test_foreign_rows_come_from_the_pool_and_keep_their_label(tickets, german):
    out = replace_with_foreign(tickets, german, 0.2, np.random.default_rng(1))
    replaced = out["text"].str.startswith("Mein Router")
    assert replaced.sum() == 60
    assert (out.loc[replaced, "label"] == "Technical").all()


def test_truncation_shortens_only_the_chosen_rows(tickets):
    out = truncate_texts(tickets, 0.5, (0.25, 0.5), np.random.default_rng(1))
    shorter = out["text"].str.len() < tickets["text"].str.len()
    assert shorter.sum() == 150
    assert (out.loc[shorter, "text"].str.len() <= tickets.loc[shorter, "text"].str.len() * 0.5 + 1).all()


def test_new_vocabulary_appends_the_new_product(tickets):
    out = inject_new_vocabulary(tickets, 0.3, np.random.default_rng(1))
    with_new = out["text"].map(lambda text: any(sentence in text for sentence in NEW_PRODUCT_SENTENCES))
    assert with_new.sum() == 90


def test_noise_changes_the_text_and_adds_garbage():
    rng = np.random.default_rng(1)
    original = "Please help my router is not working after the firmware update " * 3
    noisy = add_noise(original, rng, typo_rate=0.1, junk_rate=0.05, upper_rate=0.3)
    assert noisy != original
    assert any(char in noisy for char in "#$%&*~^|\\<>{}[]§¤¿¡µ¶")
    assert add_noise(original, rng, 0, 0, 0) == original


def test_degrade_is_reproducible_and_seed_dependent(tickets, german):
    first, applied = degrade(tickets, german, seed=7, config=CONFIG)
    again, _ = degrade(tickets, german, seed=7, config=CONFIG)
    other, _ = degrade(tickets, german, seed=8, config=CONFIG)
    pd.testing.assert_frame_equal(first, again)
    assert not first["text"].equals(other["text"])
    assert applied == ["surge", "foreign", "truncate", "new_vocab", "noise"]
    assert "clean_text" in first and (first["clean_text"] == first["clean_text"].str.lower()).all()


def test_degrade_only_runs_the_requested_steps(tickets, german):
    _, applied = degrade(tickets, german, seed=7, config=CONFIG, only=("truncate",))
    assert applied == ["truncate"]


def test_degrade_does_not_change_the_input(tickets, german):
    before = tickets.copy()
    degrade(tickets, german, seed=7, config=CONFIG)
    pd.testing.assert_frame_equal(tickets, before)


def test_disjoint_samples_do_not_overlap_and_keep_the_class_mix():
    data = make_tickets(900).assign(id=range(900))
    parts = disjoint_samples(data, size=250, seed=3)
    ids = [set(part["id"]) for part in parts]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for part in parts:
        assert 248 <= len(part) <= 252
        assert part["label"].value_counts().max() - part["label"].value_counts().min() <= 3


def test_disjoint_samples_reject_a_too_large_request():
    with pytest.raises(ValueError):
        disjoint_samples(make_tickets(30), size=20, seed=1)
