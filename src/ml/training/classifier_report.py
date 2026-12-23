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

SCHEMA_VERSION = "1.0"
REQUIRED_KEYS = ("schema_version", "generated_at", "champion", "candidates", "per_class", "technical")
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
        "train_seconds": round(result["train_seconds"], 1),
    }


def near_duplicate_analysis(x_train, x_test, y_test, predictions) -> list[dict]:
    """Accuracy of the champion on test tickets grouped by how close their nearest TRAIN ticket is (cosine of the
    sentence embeddings). Templated tickets repeat across the split, which lifts the score: this measures how much."""
    from src.ml.training.embeddings import SentenceEmbedder

    embedder = SentenceEmbedder()
    train_vectors = embedder.transform(x_train)
    test_vectors = embedder.transform(x_test)
    nearest = np.empty(len(test_vectors))
    for start in range(0, len(test_vectors), 512):
        nearest[start : start + 512] = (test_vectors[start : start + 512] @ train_vectors.T).max(axis=1)
    correct = np.asarray(y_test) == np.asarray(predictions)
    rows = []
    for low, high, label in SIMILARITY_BUCKETS:
        mask = (nearest >= low) & (nearest < high)
        rows.append(
            {
                "nearest_train_similarity": label,
                "tickets": int(mask.sum()),
                "share": round(float(mask.mean()), 4),
                "accuracy": round(float(correct[mask].mean()), 4) if mask.any() else None,
            }
        )
    return rows


def write_classifier_report(
    results, best, baseline, labels, n_train, n_test, data, x_test, y_test, out: Path | None = None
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
    x_train = data[["clean_text"]].drop(x_test.index)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": TARGET,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "n_train": n_train,
        "n_test": n_test,
        "selection_metric": "f1_macro",
        "champion_rule": "F1 macro >= baseline AND technical-vs-non-technical accuracy >= baseline",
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
        "near_duplicates": near_duplicate_analysis(x_train, x_test, y_test, best["predictions"]),
    }
    path = out / REPORT_NAME
    if path.is_file() and is_valid(path):
        atomic_write(out / PREVIOUS_NAME, path.read_bytes())
    atomic_write(path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return path
