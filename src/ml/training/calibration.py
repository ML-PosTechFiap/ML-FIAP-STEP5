"""Probability calibration for the triage models, fitted on out-of-fold probabilities of the TRAINING split.

The test split is never used to fit or to choose a calibrator: it only measures the result (ECE before and after).
Multiclass calibration is one-vs-rest (a sigmoid or an isotonic curve per class) followed by a renormalization, the
same scheme as scikit-learn's CalibratedClassifierCV. ECE is the top-label expected calibration error: the gap
between the confidence of the predicted class and how often it is right, averaged over equal-width bins.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

METHODS = ("sigmoid", "isotonic")
ECE_BINS = 10
_EPS = 1e-6


def expected_calibration_error(y_true, proba: np.ndarray, classes, bins: int = ECE_BINS) -> float:
    """Top-label ECE: sum over bins of (share of tickets in the bin) × |accuracy − mean confidence|."""
    classes = np.asarray(classes)
    top = proba.argmax(axis=1)
    confidence = proba.max(axis=1)
    correct = (classes[top] == np.asarray(y_true)).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def reliability_bins(y_true, proba: np.ndarray, classes, bins: int = ECE_BINS) -> list[dict]:
    """The numbers behind a reliability diagram: per bin, N, mean confidence and accuracy."""
    classes = np.asarray(classes)
    confidence = proba.max(axis=1)
    correct = (classes[proba.argmax(axis=1)] == np.asarray(y_true)).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = index == b
        rows.append(
            {
                "low": round(float(edges[b]), 2),
                "high": round(float(edges[b + 1]), 2),
                "n": int(mask.sum()),
                "confidence": round(float(confidence[mask].mean()), 4) if mask.any() else None,
                "accuracy": round(float(correct[mask].mean()), 4) if mask.any() else None,
            }
        )
    return rows


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class ProbabilityCalibrator:
    """One curve per class from the raw probability of that class (sigmoid = Platt on the logit; isotonic)."""

    def __init__(self, method: str = "sigmoid"):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method

    def fit(self, proba: np.ndarray, y, classes) -> "ProbabilityCalibrator":
        self.classes_ = np.asarray(classes)
        y = np.asarray(y)
        self.curves_ = []
        for index, label in enumerate(self.classes_):
            target = (y == label).astype(int)
            if self.method == "sigmoid":
                curve = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(proba[:, [index]]), target)
            else:
                curve = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(proba[:, index], target)
            self.curves_.append(curve)
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        columns = []
        for index, curve in enumerate(self.curves_):
            if self.method == "sigmoid":
                columns.append(curve.predict_proba(_logit(proba[:, [index]]))[:, 1])
            else:
                columns.append(curve.predict(proba[:, index]))
        calibrated = np.column_stack(columns) + _EPS  # isotonic can give 0 for every class of a row
        return calibrated / calibrated.sum(axis=1, keepdims=True)


def choose_method(proba: np.ndarray, y, classes, seed: int) -> tuple[str, dict[str, float]]:
    """The method with the lower ECE when each half of the validation rows calibrates the other half (2 swaps)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    halves = [order[::2], order[1::2]]
    scores = {}
    for method in METHODS:
        errors = []
        for fit_rows, eval_rows in (halves, halves[::-1]):
            calibrator = ProbabilityCalibrator(method).fit(proba[fit_rows], y[fit_rows], classes)
            errors.append(expected_calibration_error(y[eval_rows], calibrator.transform(proba[eval_rows]), classes))
        scores[method] = float(np.mean(errors))
    return min(scores, key=scores.get), scores


class CalibratedModel:
    """A fitted pipeline plus its calibrator, with the scikit-learn surface the API and MLflow use.

    `predict` is the argmax of the calibrated probabilities, the same rule the API applies, so the metrics measure
    what /triage returns."""

    def __init__(self, pipeline, calibrator: ProbabilityCalibrator):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.classes_ = pipeline.classes_

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.calibrator.transform(self.pipeline.predict_proba(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
