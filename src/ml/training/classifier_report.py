"""The classifier report (artifacts/quality/classifier.json) read by the Quality screen of /demo.

One JSON per training run; the previous one is rotated to classifier_previous.json (same pattern as the RAG report).
It holds only metrics and queue names: no ticket text and no personal data."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from src.config import SEED, TARGET, TECHNICAL_QUEUES, TEST_SIZE
from src.rag.quality_report import atomic_write

SCHEMA_VERSION = "1.1"  # 1.1: honest evaluation (leak-free split, hard subset, external, bootstrap intervals)
REQUIRED_KEYS = ("schema_version", "generated_at", "champion", "candidates", "per_class", "technical")
EVALUATION_PARTS = ("old_split", "leak_free", "hard_subset", "external")
QUALITY_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "quality"
REPORT_NAME, PREVIOUS_NAME = "classifier.json", "classifier_previous.json"
SIMILARITY_BUCKETS = ((0.95, 1.01, ">= 0.95"), (0.85, 0.95, "0.85 - 0.95"), (0.0, 0.85, "< 0.85"))


def is_valid(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and all(key in data for key in REQUIRED_KEYS)


def _candidate_row(result: dict) -> dict:
    return {
        "name": result["name"],
        "f1_macro": round(result["f1_macro"], 4),
        "accuracy": round(result["accuracy"], 4),
        "f1_weighted": round(result["f1_weighted"], 4),
        "technical_accuracy": round(result["technical"]["accuracy"], 4),
        "cv_f1_macro_mean": round(result["cv_f1_macro_mean"], 4),
        "cv_f1_macro_std": round(result["cv_f1_macro_std"], 4),
        "ece_before": round(result["ece_before"], 4),
        "ece_after": round(result["ece_after"], 4),
        "calibration_method": result["calibration_method"],
        "cv_technical_accuracy": round(result["cv_technical_accuracy"], 4),
        "train_seconds": round(result["train_seconds"], 1),
        "evaluation": _evaluation(result["evaluation"]),
    }


def _round(value):
    """Round every float of a nested structure; the report never carries a null (bool and int pass through)."""
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round(item) for item in value]
    return round(value, 4) if isinstance(value, float) else value


def _evaluation(evaluation: dict) -> dict:
    """old split (a), leak-free split (b), hard subset (c), external: each with 95% bootstrap intervals."""
    return {part: _round(evaluation[part]) for part in EVALUATION_PARTS}


def has_null(value) -> bool:
    if value is None:
        return True
    if isinstance(value, dict):
        return any(has_null(item) for item in value.values())
    if isinstance(value, list):
        return any(has_null(item) for item in value)
    return False


def near_duplicate_analysis(nearest, correct) -> list[dict]:
    """Accuracy on the OLD random split's test tickets grouped by the cosine to the nearest TRAIN ticket. Templated
    tickets repeat across that split, which lifts its score: this measures how much. Empty buckets are left out."""
    nearest, correct = np.asarray(nearest), np.asarray(correct)
    rows = []
    for low, high, label in SIMILARITY_BUCKETS:
        mask = (nearest >= low) & (nearest < high)
        if mask.any():
            rows.append(
                {
                    "nearest_train_similarity": label,
                    "tickets": int(mask.sum()),
                    "share": round(float(mask.mean()), 4),
                    "accuracy": round(float(correct[mask].mean()), 4),
                }
            )
    return rows


def write_classifier_report(
    results, best, baseline, labels, split_info, y_test, old_best, old_nearest, y_old_test, out: Path | None = None
):
    out = out or QUALITY_DIR
    out.mkdir(parents=True, exist_ok=True)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, best["predictions"], labels=labels, zero_division=0
    )
    per_class = [
        {
            "label": label,
            "technical": label in TECHNICAL_QUEUES,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
    ]
    old_correct = np.asarray(y_old_test) == np.asarray(old_best["old"]["predictions"])
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": TARGET,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "n_train": split_info["n_train"],
        "n_test": split_info["n_test"],
        "split": {
            **_round(split_info),
            "method": "StratifiedGroupKFold over groups of near-duplicates (cosine >= threshold or same text hash)",
        },
        "selection_metric": "cv_f1_macro_mean",
        "champion_rule": (
            "development data only (grouped CV of the train split): CV F1 macro >= baseline AND CV "
            "technical-vs-non-technical accuracy >= baseline; the test splits and the external set only measure"
        ),
        "champion_changed": old_best["name"] != best["name"],
        "old_split_champion": {**_candidate_row(old_best), "model_name": old_best["name"]},
        "baseline": {key: round(value, 4) if isinstance(value, float) else value for key, value in baseline.items()},
        "champion": {**_candidate_row(best), "model_name": best["name"]},
        "candidates": [_candidate_row(result) for result in results],
        "per_class": per_class,
        "technical": {
            "queues": sorted(TECHNICAL_QUEUES),
            **{
                key: (round(value, 4) if isinstance(value, float) else value)
                for key, value in best["technical"].items()
            },
        },
        "calibration": {
            "method": best["calibration_method"],
            "fitted_on": "out-of-fold probabilities of the training split (5 folds); the test split only measures",
            "ece_before": round(best["ece_before"], 4),
            "ece_after": round(best["ece_after"], 4),
            "reliability_after": best["reliability_after"],
        },
        "routing": {
            "top2_min_probability": best["routing"]["chosen"],
            "chosen_on": "calibrated out-of-fold train probabilities (max F1 of the technical class)",
            "grid": [{k: round(v, 4) for k, v in row.items()} for row in best["routing"]["grid"]],
        },
        "near_duplicates": near_duplicate_analysis(old_nearest, old_correct),
    }
    report["calibration"]["reliability_after"] = [row for row in report["calibration"]["reliability_after"] if row["n"]]
    if has_null(report):
        raise ValueError("O relatório do classificador não pode ter campos nulos.")
    path = out / REPORT_NAME
    if path.is_file() and is_valid(path):
        atomic_write(out / PREVIOUS_NAME, path.read_bytes())
    atomic_write(path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return path
