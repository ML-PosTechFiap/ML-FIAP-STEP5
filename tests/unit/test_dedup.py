"""Near-duplicate groups, the leak-free split, bootstrap intervals and the external set. Offline, synthetic vectors."""

import json

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.ml.evaluation.external import load_external, overlap_with_train
from src.ml.evaluation.metrics import bootstrap_metrics
from src.ml.training import classifier_report
from src.ml.training.calibration import expected_calibration_error
from src.ml.training.dedup import (
    group_stats,
    grouped_folds,
    grouped_holdout,
    leakage_check,
    nearest_similarity,
    similarity_groups,
    text_hash,
)

CLASSES = np.array(["Billing and Payments", "IT Support", "Technical Support"])


def _unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _templated(n_templates=60, copies=4, seed=0):
    """`n_templates` random directions, each repeated `copies` times with a small noise (near-duplicates)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_templates, 32))
    vectors = _unit(np.repeat(base, copies, axis=0) + rng.normal(scale=0.03, size=(n_templates * copies, 32)))
    labels = np.repeat(CLASSES[np.arange(n_templates) % 3], copies)
    texts = [f"ticket {i}" for i in range(len(vectors))]
    return vectors, labels, texts


def test_near_duplicates_share_a_group_and_distinct_tickets_do_not():
    vectors, _, texts = _templated()
    groups = similarity_groups(vectors, texts, 0.85)
    assert len(set(groups)) == 60
    assert all(len(set(groups[i * 4 : i * 4 + 4])) == 1 for i in range(60))


def test_identical_text_hash_joins_a_group_even_with_different_vectors():
    vectors = _unit(np.eye(4, 8))
    groups = similarity_groups(vectors, ["same text", "other", "Same   Text", "another"], 0.85)
    assert groups[0] == groups[2] and len({groups[0], groups[1], groups[3]}) == 3
    assert text_hash("Same   Text") == text_hash("same text")


def test_a_random_split_leaks_near_duplicates_and_the_grouped_split_does_not():
    """Negative test with a synthetic pair set: the plain split puts copies on both sides, the grouped one never."""
    vectors, labels, texts = _templated()
    groups = similarity_groups(vectors, texts, 0.85)
    random_train, random_test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=42
    )
    assert leakage_check(groups, random_train, random_test) > 0  # the leak exists...
    train, test = grouped_holdout(labels, groups, 0.2, 42)
    assert leakage_check(groups, train, test) == 0  # ...and the grouped split removes it
    assert nearest_similarity(vectors[test], vectors[train]).max() < 0.85
    assert 0.1 < len(test) / len(labels) < 0.35


def test_no_group_crosses_two_cv_folds():
    vectors, labels, texts = _templated()
    groups = similarity_groups(vectors, texts, 0.85)
    for fit, held in grouped_folds(labels, groups, 5, 42):
        assert leakage_check(groups, fit, held) == 0


def test_split_is_deterministic():
    vectors, labels, texts = _templated()
    groups = similarity_groups(vectors, texts, 0.85)
    first, second = grouped_holdout(labels, groups), grouped_holdout(labels, groups)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    assert group_stats(groups)["groups"] == 60


def _predictions(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = rng.choice(CLASSES, size=n)
    proba = rng.dirichlet(np.ones(3), size=n)
    return y, proba, CLASSES[proba.argmax(axis=1)]


def test_bootstrap_matches_the_plain_metrics_and_is_deterministic():
    y, proba, predicted = _predictions()
    first = bootstrap_metrics(y, predicted, proba, CLASSES, resamples=200)
    second = bootstrap_metrics(y, predicted, proba, CLASSES, resamples=200)
    assert first == second  # difference 0.0
    assert first["f1_macro"]["value"] == pytest.approx(f1_score(y, predicted, average="macro"))
    assert first["accuracy"]["value"] == pytest.approx((y == predicted).mean())
    assert first["ece"]["value"] == pytest.approx(expected_calibration_error(y, proba, CLASSES))
    for name in ("f1_macro", "accuracy", "ece"):
        assert first[name]["low"] <= first[name]["value"] <= first[name]["high"]
    assert first["resamples"] == 200 and first["n"] == 400


def test_bootstrap_interval_narrows_with_more_rows():
    wide = bootstrap_metrics(*(lambda y, p, q: (y, q, p))(*_predictions(n=100)), CLASSES, resamples=300)
    narrow = bootstrap_metrics(*(lambda y, p, q: (y, q, p))(*_predictions(n=2000)), CLASSES, resamples=300)
    assert narrow["accuracy"]["high"] - narrow["accuracy"]["low"] < wide["accuracy"]["high"] - wide["accuracy"]["low"]


def test_missing_or_broken_external_file_is_not_an_error(tmp_path):
    assert load_external(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert load_external(tmp_path / "bad.json") is None
    (tmp_path / "object.json").write_text("{}", encoding="utf-8")
    assert load_external(tmp_path / "object.json") is None


def test_external_loader_accepts_the_documented_shapes_and_counts_invalid_rows(tmp_path):
    path = tmp_path / "external.json"
    path.write_text(
        json.dumps(
            [
                {"text": "My VPN keeps dropping every hour", "queue": "IT Support"},
                {"subject": "Invoice", "body": "I was charged twice", "label": "Billing and Payments"},
                {"text": "no label here"},
                {"text": "wrong queue", "queue": "Not A Queue"},
                "not an object",
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_external(path, ["IT Support", "Billing and Payments"])
    assert loaded["labels"] == ["IT Support", "Billing and Payments"]
    assert loaded["n_invalid"] == 3 and len(loaded["texts"]) == 2


def test_external_overlap_flags_same_hash_and_similarity_at_or_above_095():
    train_vectors = _unit(np.eye(3, 8))
    train_texts = ["alpha ticket", "beta ticket", "gamma ticket"]
    near = _unit(train_vectors[:1] + 0.05 * np.eye(8)[[5]])  # cosine ~ 0.9988 to train[0]
    far = _unit(np.eye(8)[[6]])
    vectors = np.vstack([train_vectors[1:2], near, far])
    texts = ["Beta  Ticket", "something else", "unrelated"]  # 1st: same hash as train; 2nd: too close; 3rd: independent
    result = overlap_with_train(texts, vectors, train_texts, train_vectors)
    assert result["same_hash"] == 1 and result["too_similar"] == 2  # the 1st is also cosine 1.0 to train[1]
    assert result["keep"].tolist() == [False, False, True]
    assert result["max_similarity"] >= 0.95


def test_report_contract_never_has_a_null():
    assert not classifier_report.has_null({"a": [1, {"b": 0.0}], "c": "x", "d": False})
    assert classifier_report.has_null({"a": [1, {"b": None}]})
    unavailable = {"available": False, "reason": "triage_external.json not found or unreadable"}
    rounded = classifier_report._evaluation({part: unavailable for part in classifier_report.EVALUATION_PARTS})
    assert not classifier_report.has_null(rounded)
    rows = classifier_report.near_duplicate_analysis(np.array([0.2, 0.2]), np.array([True, False]))
    assert [row["nearest_train_similarity"] for row in rows] == ["< 0.85"] and not classifier_report.has_null(rows)


def test_group_bootstrap_interval_is_at_least_as_wide_as_row_bootstrap_for_correlated_groups():
    rng = np.random.default_rng(3)
    n_groups, size = 60, 10
    groups = np.repeat(np.arange(n_groups), size)
    y = np.tile(np.array(CLASSES), n_groups * size)[: n_groups * size]
    group_ok = rng.random(n_groups) < 0.5  # every ticket of a group is right or wrong together
    predicted = np.where(group_ok[groups], y, np.roll(y, 1))
    proba = np.full((len(y), len(CLASSES)), 1 / len(CLASSES))
    by_row = bootstrap_metrics(y, predicted, proba, CLASSES, resamples=400)
    by_group = bootstrap_metrics(y, predicted, proba, CLASSES, resamples=400, groups=groups)
    width = lambda r: r["accuracy"]["high"] - r["accuracy"]["low"]  # noqa: E731
    assert by_group["unit"] == "group" and by_group["n_groups"] == n_groups and by_row["unit"] == "row"
    assert width(by_group) >= width(by_row)
    assert by_group["accuracy"]["value"] == by_row["accuracy"]["value"]
    assert by_group == bootstrap_metrics(y, predicted, proba, CLASSES, resamples=400, groups=groups)
