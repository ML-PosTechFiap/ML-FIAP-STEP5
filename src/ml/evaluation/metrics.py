"""Metrics and evaluation artifacts (confusion matrix, per-class report) for the triage models."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def save_confusion_matrix(y_true, y_pred, labels: list[str], path: Path, title: str) -> Path:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_classification_report(y_true, y_pred, labels: list[str], path: Path) -> Path:
    path.write_text(classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0), encoding="utf-8")
    return path


def per_class_f1(y_true, y_pred, labels: list[str]) -> dict[str, float]:
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {label: float(score) for label, score in zip(labels, np.atleast_1d(scores), strict=True)}


def technical_binary(labels, technical_queues) -> np.ndarray:
    """1 where the queue is one of the technical support queues, else 0."""
    return np.isin(np.asarray(labels), list(technical_queues)).astype(int)


def technical_metrics(y_true, y_pred, technical_queues) -> dict:
    """Technical vs non-technical: accuracy, F1 per class and the 2x2 confusion matrix (rows = real, cols = predicted;
    order [non-technical, technical])."""
    real = technical_binary(y_true, technical_queues)
    predicted = technical_binary(y_pred, technical_queues)
    scores = f1_score(real, predicted, labels=[0, 1], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(real, predicted)),
        "f1_non_technical": float(scores[0]),
        "f1_technical": float(scores[1]),
        "f1_macro": float(scores.mean()),
        "confusion_matrix": confusion_matrix(real, predicted, labels=[0, 1]).tolist(),
        "classes": ["non-technical", "technical"],
    }


def save_technical_confusion_matrix(matrix: list[list[int]], path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=["non-technical", "technical"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# --- Bootstrap confidence intervals (E2) -----------------------------------------------------------------------

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
ECE_BINS = 10


def _macro_f1_from_codes(true_codes: np.ndarray, pred_codes: np.ndarray, n_classes: int) -> float:
    """Macro F1 over the classes that appear in the truth or in the predictions (what scikit-learn does by default)."""
    confusion = np.bincount(true_codes * n_classes + pred_codes, minlength=n_classes**2).reshape(n_classes, n_classes)
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    present = (support + predicted) > 0
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(n_classes), where=(support + predicted) > 0)
    return float(f1[present].mean())


def _ece(confidence: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    counts = np.bincount(index, minlength=bins).astype(float)
    confidence_sum = np.bincount(index, weights=confidence, minlength=bins)
    correct_sum = np.bincount(index, weights=correct, minlength=bins)
    used = counts > 0
    return float((np.abs(correct_sum[used] - confidence_sum[used]) / len(confidence)).sum())


def bootstrap_metrics(
    y_true, y_pred, proba, classes, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED, groups=None
) -> dict:
    """F1 macro, accuracy and ECE with a 95% percentile-bootstrap interval (fixed seed, so the same predictions always
    give the same interval). `value` is the plain metric on all rows.

    Without `groups` the rows are resampled one by one. With `groups` (near-duplicate group ids, one per row) whole
    groups are resampled with replacement: tickets of one group are correlated, so resampling rows alone makes the
    interval too narrow. `unit` in the result says which one was used."""
    classes = np.asarray(classes)
    lookup = {label: index for index, label in enumerate(classes)}
    true_codes = np.array([lookup[label] for label in np.asarray(y_true)])
    pred_codes = np.array([lookup[label] for label in np.asarray(y_pred)])
    proba = np.asarray(proba, dtype=float)
    confidence = proba.max(axis=1)
    correct = (true_codes == pred_codes).astype(float)
    k, n = len(classes), len(true_codes)

    def metrics(rows):
        return (
            _macro_f1_from_codes(true_codes[rows], pred_codes[rows], k),
            float(correct[rows].mean()),
            _ece(confidence[rows], correct[rows]),
        )

    point = metrics(np.arange(n))
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = np.array([metrics(rng.integers(0, n, n)) for _ in range(resamples)])
        extra = {"unit": "row"}
    else:
        _, inverse = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
        draws = np.array(
            [
                metrics(np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]))
                for _ in range(resamples)
            ]
        )
        extra = {"unit": "group", "n_groups": len(members)}
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    result = {"n": int(n), "resamples": int(resamples), "seed": int(seed), **extra}
    for position, name in enumerate(("f1_macro", "accuracy", "ece")):
        result[name] = {"value": point[position], "low": float(low[position]), "high": float(high[position])}
    return result
