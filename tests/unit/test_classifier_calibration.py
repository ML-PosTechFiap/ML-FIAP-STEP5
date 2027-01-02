"""Offline unit tests for classifier calibration (ECE, Brier score) and abstention curve."""

import numpy as np
import pytest

from src.ml.evaluation.calibration import (
    evaluate_calibration,
    expected_calibration_error,
    multiclass_brier_score,
)


def test_perfectly_calibrated_confident_predictions() -> None:
    y_true = [0, 1, 2, 0]
    y_prob = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ]
    )
    report = evaluate_calibration(y_true, y_prob, n_bins=5)
    assert report.ece == 0.0
    assert report.brier_score == 0.0
    assert report.total_samples == 4
    assert all(pt.coverage == 1.0 and pt.selective_accuracy == 1.0 for pt in report.abstention_curve)


def test_overconfident_wrong_predictions_increase_ece_and_brier() -> None:
    y_true = [0, 1, 0, 1]
    y_prob = np.array(
        [
            [0.95, 0.05],  # correct, high conf
            [0.95, 0.05],  # wrong, high conf
            [0.60, 0.40],  # correct, medium conf
            [0.45, 0.55],  # correct, low conf
        ]
    )
    report = evaluate_calibration(y_true, y_prob, n_bins=5, thresholds=(0.5, 0.9))
    assert report.ece > 0.1
    assert report.brier_score > 0.2
    assert report.abstention_curve[0].coverage == 1.0
    assert report.abstention_curve[1].coverage == 0.5
    assert report.abstention_curve[1].selective_accuracy == 0.5


def test_empty_and_invalid_inputs() -> None:
    ece, bins = expected_calibration_error([], np.empty((0, 2)))
    assert ece == 0.0
    assert bins == ()
    assert multiclass_brier_score([], np.empty((0, 2))) == 0.0

    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0], np.array([[1.0, 0.0]]), n_bins=0)

    with pytest.raises(ValueError, match="shape"):
        multiclass_brier_score([0, 1], np.array([[1.0, 0.0]]))
