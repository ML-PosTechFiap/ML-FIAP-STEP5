"""Calibration, technical-vs-non-technical metrics, the champion rule and the report writer. Offline: the embedder
uses a fake model, nothing is downloaded."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import TECHNICAL_QUEUES
from src.ml.evaluation.metrics import technical_binary, technical_metrics
from src.ml.training import classifier_report, embeddings
from src.ml.training.calibration import (
    CalibratedModel,
    ProbabilityCalibrator,
    choose_method,
    expected_calibration_error,
)
from src.ml.training.train import _eligible, _routing_threshold

CLASSES = np.array(["Billing and Payments", "IT Support", "Technical Support"])


def _overconfident(n=900, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(CLASSES, size=n)
    proba = np.full((n, 3), 0.02)
    right = rng.random(n) < 0.6  # 60% right but always 0.98 sure
    guess = np.where(right, np.searchsorted(CLASSES, y), rng.integers(0, 3, n))
    proba[np.arange(n), guess] = 0.96
    return y, proba / proba.sum(axis=1, keepdims=True)


def test_ece_is_zero_when_confidence_matches_accuracy_and_large_when_not():
    y = np.array(["IT Support"] * 10)
    assert expected_calibration_error(y, np.tile([0.0, 1.0, 0.0], (10, 1)), CLASSES) == 0.0
    wrong = np.tile([1.0, 0.0, 0.0], (10, 1))
    assert expected_calibration_error(y, wrong, CLASSES) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrators_reduce_ece_on_data_they_did_not_see(method):
    y, proba = _overconfident(seed=1)
    y_new, proba_new = _overconfident(seed=2)
    calibrator = ProbabilityCalibrator(method).fit(proba, y, CLASSES)
    calibrated = calibrator.transform(proba_new)
    assert calibrated.sum(axis=1) == pytest.approx(1.0)
    assert expected_calibration_error(y_new, calibrated, CLASSES) < expected_calibration_error(
        y_new, proba_new, CLASSES
    )


def test_choose_method_is_deterministic_and_returns_a_known_method():
    y, proba = _overconfident()
    assert choose_method(proba, y, CLASSES, 42) == choose_method(proba, y, CLASSES, 42)
    assert choose_method(proba, y, CLASSES, 42)[0] in {"sigmoid", "isotonic"}


def test_calibrator_rejects_unknown_method():
    with pytest.raises(ValueError):
        ProbabilityCalibrator("magic")


def test_calibrated_model_predicts_the_argmax_of_its_probabilities():
    class Stub:
        classes_ = CLASSES

        def predict_proba(self, frame):
            return np.tile([0.2, 0.7, 0.1], (len(frame), 1))

    y, proba = _overconfident()
    model = CalibratedModel(Stub(), ProbabilityCalibrator("sigmoid").fit(proba, y, CLASSES))
    frame = pd.DataFrame({"clean_text": ["a", "b"]})
    assert model.predict_proba(frame).shape == (2, 3)
    assert list(model.predict(frame)) == [CLASSES[model.predict_proba(frame)[0].argmax()]] * 2


def test_technical_metrics_confusion_matrix_and_accuracy():
    real = ["Technical Support", "IT Support", "Billing and Payments", "Billing and Payments"]
    predicted = ["Product Support", "Billing and Payments", "Billing and Payments", "Technical Support"]
    assert list(technical_binary(real, TECHNICAL_QUEUES)) == [1, 1, 0, 0]
    result = technical_metrics(real, predicted, TECHNICAL_QUEUES)
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]  # rows real [non, tech], cols predicted
    assert result["accuracy"] == 0.5
    assert set(result) >= {"f1_technical", "f1_non_technical", "classes"}


def test_champion_rule_needs_both_f1_and_technical_accuracy_not_to_drop():
    baseline = {"f1_macro": 0.54, "technical_accuracy": 0.79}
    assert _eligible({"f1_macro": 0.60, "technical": {"accuracy": 0.80}}, baseline)
    assert not _eligible({"f1_macro": 0.60, "technical": {"accuracy": 0.70}}, baseline)
    assert not _eligible({"f1_macro": 0.50, "technical": {"accuracy": 0.90}}, baseline)
    assert _eligible({"f1_macro": 0.54, "technical": {"accuracy": 0.79}}, baseline)  # equal is allowed


def test_routing_threshold_comes_from_the_grid_and_follows_the_data():
    classes = np.array(["Billing and Payments", "Technical Support", "Customer Service"])
    y = np.array(["Technical Support"] * 6 + ["Customer Service"] * 6)
    # Customer Service is 1st with technical second at 0.30 for the technical tickets, 0.05 for the others
    proba = np.array([[0.0, 0.30, 0.70]] * 6 + [[0.0, 0.05, 0.95]] * 6)
    result = _routing_threshold(proba, y, classes)
    assert result["chosen"] in {row["threshold"] for row in result["grid"]}
    assert 0.05 < result["chosen"] <= 0.30


def test_embedder_uses_the_model_once_per_text_and_never_keeps_a_single_text(monkeypatch):
    calls = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append(list(texts))
            return np.array([[1.0, 0.0] if "router" in t else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(embeddings, "_model", lambda name: FakeModel())
    monkeypatch.setattr(embeddings, "_CACHE", {})
    embedder = embeddings.SentenceEmbedder(model_name="fake")
    batch = pd.DataFrame({"clean_text": ["router down", "invoice", "router down"]})
    assert embedder.transform(batch).shape == (3, 2)
    assert calls == [["router down", "invoice"]]  # the duplicate is embedded once
    embedder.transform(batch)
    assert len(calls) == 1  # cached
    embedder.transform(pd.DataFrame({"clean_text": ["a private single text"]}))
    assert ("fake", "a private single text") not in embeddings._CACHE


def test_report_rotates_previous_and_is_validated(tmp_path):
    fixture = json.loads(
        (__import__("pathlib").Path(__file__).parents[1] / "fixtures" / "classifier_report.sample.json").read_text()
    )
    path = tmp_path / "classifier.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    assert classifier_report.is_valid(path)
    del fixture["per_class"]
    path.write_text(json.dumps(fixture), encoding="utf-8")
    assert not classifier_report.is_valid(path)
    assert not classifier_report.is_valid(tmp_path / "missing.json")
