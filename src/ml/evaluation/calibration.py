"""Offline probability calibration (ECE, Brier score) and abstention-curve evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationBin:
    """Single reliability-diagram bin."""

    bin_low: float
    bin_high: float
    count: int
    avg_confidence: float
    accuracy: float


@dataclass(frozen=True)
class AbstentionPoint:
    """Coverage and selective accuracy at a given confidence threshold."""

    threshold: float
    coverage: float
    selective_accuracy: float
    accepted_count: int


@dataclass(frozen=True)
class CalibrationReport:
    """Complete offline calibration report for a classifier."""

    ece: float
    brier_score: float
    total_samples: int
    bins: tuple[CalibrationBin, ...]
    abstention_curve: tuple[AbstentionPoint, ...]


def expected_calibration_error(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, tuple[CalibrationBin, ...]]:
    """Compute Expected Calibration Error (ECE) and reliability bins."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    y_true_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    if len(y_true_arr) == 0:
        return 0.0, ()
    if probs.ndim != 2 or probs.shape[0] != len(y_true_arr):
        raise ValueError("y_prob must have shape (n_samples, n_classes)")

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == y_true_arr).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    ece = 0.0
    n = len(y_true_arr)

    for i in range(n_bins):
        low, high = float(edges[i]), float(edges[i + 1])
        mask = (confidences >= low) & (confidences <= high) if i == 0 else (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(CalibrationBin(low, high, 0, 0.0, 0.0))
            continue
        avg_conf = float(np.mean(confidences[mask]))
        acc = float(np.mean(correct[mask]))
        ece += (count / n) * abs(acc - avg_conf)
        bins.append(CalibrationBin(round(low, 4), round(high, 4), count, round(avg_conf, 4), round(acc, 4)))

    return round(float(ece), 4), tuple(bins)


def multiclass_brier_score(y_true: np.ndarray | list[int], y_prob: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error against one-hot targets)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    if len(y_true_arr) == 0:
        return 0.0
    if probs.ndim != 2 or probs.shape[0] != len(y_true_arr):
        raise ValueError("y_prob must have shape (n_samples, n_classes)")
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true_arr)), y_true_arr] = 1.0
    return round(float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))), 4)


def confidence_abstention_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> tuple[AbstentionPoint, ...]:
    """Compute coverage and selective accuracy across confidence thresholds."""
    y_true_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    n = len(y_true_arr)
    if n == 0:
        return ()

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = predictions == y_true_arr

    points: list[AbstentionPoint] = []
    for thr in thresholds:
        mask = confidences >= thr
        accepted = int(np.sum(mask))
        coverage = round(accepted / n, 4)
        sel_acc = round(float(np.mean(correct[mask])), 4) if accepted > 0 else 0.0
        points.append(
            AbstentionPoint(
                threshold=thr, coverage=coverage, selective_accuracy=sel_acc, accepted_count=accepted
            )
        )
    return tuple(points)


def evaluate_calibration(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray,
    n_bins: int = 10,
    thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> CalibrationReport:
    """Run full offline calibration and abstention-curve evaluation."""
    ece, bins = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    brier = multiclass_brier_score(y_true, y_prob)
    curve = confidence_abstention_curve(y_true, y_prob, thresholds=thresholds)
    return CalibrationReport(
        ece=ece,
        brier_score=brier,
        total_samples=len(y_true),
        bins=bins,
        abstention_curve=curve,
    )
