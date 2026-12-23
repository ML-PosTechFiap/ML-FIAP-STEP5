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
