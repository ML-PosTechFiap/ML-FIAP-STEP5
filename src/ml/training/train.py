"""Trains and compares the triage models, tracking everything in the local MLflow.

Usage: uv run python -m src.ml.training.train [--models tfidf_logreg,tfidf_linearsvc]

Each candidate is one MLflow run (parameters, metrics, confusion matrix, per-class report and the model with its
signature). The best by F1 macro is registered in the local Model Registry (alias "champion") and exported to
models/trained/triage_model.joblib, which the API loads.
"""

import argparse
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import sklearn
import skops.io as sio
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    DATASET_FILE,
    DATASET_REPO,
    LANGUAGE,
    MLFLOW_ARTIFACT_ROOT,
    MLFLOW_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    REGISTERED_MODEL,
    SEED,
    TARGET,
    TECHNICAL_QUEUES,
    TEST_SIZE,
)
from src.ml.evaluation.metrics import (
    classification_metrics,
    per_class_f1,
    save_classification_report,
    save_confusion_matrix,
    save_technical_confusion_matrix,
    technical_binary,
    technical_metrics,
)
from src.ml.preprocessing.dataset import load_processed
from src.ml.training.calibration import (
    CalibratedModel,
    ProbabilityCalibrator,
    choose_method,
    expected_calibration_error,
    reliability_bins,
)
from src.ml.training.classifier_report import write_classifier_report
from src.ml.training.pipelines import TEXT_COLUMN, candidate_pipelines

SELECTION_METRIC = "f1_macro"
REFERENCE_MODEL = "tfidf_logreg"


def setup_mlflow() -> str:
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        return mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACT_ROOT)
    return experiment.experiment_id


def _flat_params(pipeline) -> dict[str, str]:
    params = {}
    for key, value in pipeline.get_params(deep=True).items():
        if "__" in key and not callable(value) and not hasattr(value, "fit"):
            params[key] = str(value)[:250]
    return params


CV_FOLDS = 5
THRESHOLD_GRID = [round(0.05 * step, 2) for step in range(1, 13)]  # 0.05 .. 0.60


def _routing_threshold(oof_proba, y_train, classes) -> dict:
    """The "second queue is technical" threshold of the RAG routing, chosen on the calibrated OUT-OF-FOLD train
    probabilities (never on test): the value that maximizes the F1 of the technical class (technical = top queue is
    technical, or the second queue is technical with probability >= t)."""
    classes = np.asarray(classes)
    technical_column = np.isin(classes, list(TECHNICAL_QUEUES))
    real = technical_binary(y_train, TECHNICAL_QUEUES)
    order = np.argsort(-oof_proba, axis=1)
    top, second = order[:, 0], order[:, 1]
    second_probability = oof_proba[np.arange(len(oof_proba)), second]
    rows = []
    for threshold in THRESHOLD_GRID:
        predicted = (technical_column[top] | (technical_column[second] & (second_probability >= threshold))).astype(int)
        scores = f1_score(real, predicted, labels=[0, 1], average=None, zero_division=0)
        rows.append(
            {"threshold": threshold, "accuracy": float((real == predicted).mean()), "f1_technical": float(scores[1])}
        )
    best = max(rows, key=lambda row: (row["f1_technical"], -row["threshold"]))
    return {"chosen": best["threshold"], "grid": rows}


def _crossfit_calibrated(oof, y_train, classes, method) -> np.ndarray:
    """Calibrated probabilities for every train row from a calibrator that never saw that row (cross-fit): each
    fold is calibrated by a curve fitted on the OTHER folds of the out-of-fold probabilities. The routing threshold
    is chosen on these, not on the rows the final calibrator was fitted on."""
    result = np.zeros_like(oof)
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED + 1)
    for fit_rows, held_rows in folds.split(oof, y_train):
        curve = ProbabilityCalibrator(method).fit(oof[fit_rows], y_train[fit_rows], classes)
        result[held_rows] = curve.transform(oof[held_rows])
    return result


def _slug(label: str) -> str:
    return label.lower().replace(" ", "_")


def _fit_candidate(name, pipeline, x_train, y_train, x_test, y_test, labels):
    """5-fold out-of-fold probabilities on TRAIN -> CV F1 macro + calibrator; then the final fit on the whole train."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    started = time.perf_counter()
    oof = np.zeros((len(x_train), len(labels)))
    fold_f1 = []
    y_array = np.asarray(y_train)
    for fit_rows, val_rows in folds.split(x_train, y_train):
        fold_model = clone(pipeline).fit(x_train.iloc[fit_rows], y_array[fit_rows])
        proba = fold_model.predict_proba(x_train.iloc[val_rows])
        oof[val_rows] = proba
        fold_f1.append(f1_score(y_array[val_rows], fold_model.classes_[proba.argmax(axis=1)], average="macro"))
    pipeline.fit(x_train, y_train)
    classes = pipeline.classes_
    method, method_ece = choose_method(oof, y_array, classes, SEED)
    calibrator = ProbabilityCalibrator(method).fit(oof, y_array, classes)
    model = CalibratedModel(pipeline, calibrator)
    raw_proba = pipeline.predict_proba(x_test)
    calibrated_proba = calibrator.transform(raw_proba)
    predictions = classes[calibrated_proba.argmax(axis=1)]
    raw_predictions = classes[raw_proba.argmax(axis=1)]
    oof_calibrated = _crossfit_calibrated(oof, y_array, classes, method)
    return {
        "name": name,
        "model": model,
        "predictions": predictions,
        "raw_f1_macro": float(f1_score(y_test, raw_predictions, average="macro")),
        "cv_f1_macro_mean": float(np.mean(fold_f1)),
        "cv_f1_macro_std": float(np.std(fold_f1)),
        "calibration_method": method,
        "calibration_ece_cv": method_ece,
        "ece_before": expected_calibration_error(y_test, raw_proba, classes),
        "ece_after": expected_calibration_error(y_test, calibrated_proba, classes),
        "reliability_before": reliability_bins(y_test, raw_proba, classes),
        "reliability_after": reliability_bins(y_test, calibrated_proba, classes),
        "routing": _routing_threshold(oof_calibrated, y_array, classes),
        "train_seconds": time.perf_counter() - started,
    }


def _eligible(result: dict, baseline: dict) -> bool:
    """Champion rule: F1 macro >= current AND technical-vs-non-technical accuracy does not drop."""
    return (
        result["f1_macro"] >= baseline["f1_macro"] - 1e-9
        and result["technical"]["accuracy"] >= baseline["technical_accuracy"] - 1e-9
    )


def train(model_names: list[str] | None = None) -> dict:
    data = load_processed()
    x_train, x_test, y_train, y_test = train_test_split(
        data[[TEXT_COLUMN]], data["label"], test_size=TEST_SIZE, stratify=data["label"], random_state=SEED
    )
    labels = sorted(data["label"].unique())
    experiment_id = setup_mlflow()
    candidates = candidate_pipelines(SEED)
    if model_names:
        candidates = {name: candidates[name] for name in model_names}

    results = []
    for name, pipeline in candidates.items():
        with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
            mlflow.set_tags({"model_family": name, "dataset": DATASET_REPO, "target": TARGET, "language": LANGUAGE})
            mlflow.log_params(
                {
                    "model": name,
                    "dataset_file": DATASET_FILE,
                    "n_train": len(x_train),
                    "n_test": len(x_test),
                    "n_classes": len(labels),
                    "test_size": TEST_SIZE,
                    "seed": SEED,
                    "cv_folds": CV_FOLDS,
                    "sklearn_version": sklearn.__version__,
                }
            )
            mlflow.log_params(_flat_params(pipeline))

            fitted = _fit_candidate(name, pipeline, x_train, y_train, x_test, y_test, labels)
            predictions = fitted["predictions"]
            metrics = classification_metrics(y_test, predictions)
            technical = technical_metrics(y_test, predictions, TECHNICAL_QUEUES)
            class_f1 = per_class_f1(y_test, predictions, labels)
            mlflow.log_metrics(
                {
                    **metrics,
                    "train_seconds": fitted["train_seconds"],
                    "f1_macro_raw": fitted["raw_f1_macro"],
                    "cv_f1_macro_mean": fitted["cv_f1_macro_mean"],
                    "cv_f1_macro_std": fitted["cv_f1_macro_std"],
                    "ece_before": fitted["ece_before"],
                    "ece_after": fitted["ece_after"],
                    "technical_accuracy": technical["accuracy"],
                    "technical_f1": technical["f1_technical"],
                    "non_technical_f1": technical["f1_non_technical"],
                    "routing_top2_threshold": fitted["routing"]["chosen"],
                }
            )
            mlflow.log_param("calibration_method", fitted["calibration_method"])
            mlflow.log_metrics({f"f1_{_slug(label)}": value for label, value in class_f1.items()})

            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                save_confusion_matrix(y_test, predictions, labels, folder / "confusion_matrix.png", f"{name} — teste")
                save_classification_report(y_test, predictions, labels, folder / "classification_report.txt")
                save_technical_confusion_matrix(
                    technical["confusion_matrix"], folder / "technical_confusion_matrix.png", f"{name} — técnica x não"
                )
                (folder / "technical_metrics.json").write_text(json.dumps(technical, indent=2), encoding="utf-8")
                (folder / "f1_per_class.json").write_text(json.dumps(class_f1, indent=2), encoding="utf-8")
                (folder / "calibration.json").write_text(
                    json.dumps(
                        {
                            "method": fitted["calibration_method"],
                            "ece_before": fitted["ece_before"],
                            "ece_after": fitted["ece_after"],
                            "reliability_before": fitted["reliability_before"],
                            "reliability_after": fitted["reliability_after"],
                            "routing": fitted["routing"],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                (folder / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
                mlflow.log_artifacts(tmp, artifact_path="evaluation")

            model = fitted["model"]
            sample = x_test.iloc[:5]
            signature = infer_signature(sample, model.predict(sample))
            # MLflow 3 stores sklearn models with skops (no arbitrary pickle): the types of this project and the
            # scikit-learn helpers off skops' default allow-list are declared here, computed from the object itself.
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=signature,
                input_example=sample.iloc[:2],
                skops_trusted_types=trusted_types(model),
            )
            results.append(
                {
                    **fitted,
                    "run_id": run.info.run_id,
                    "model_uri": info.model_uri,
                    "pipeline": model,
                    "technical": technical,
                    "per_class_f1": class_f1,
                    **metrics,
                }
            )
            print(
                f"{name:24s} f1_macro={metrics['f1_macro']:.4f} (cv {fitted['cv_f1_macro_mean']:.4f}±"
                f"{fitted['cv_f1_macro_std']:.4f}) acc={metrics['accuracy']:.4f} tech_acc={technical['accuracy']:.4f} "
                f"ece {fitted['ece_before']:.3f}→{fitted['ece_after']:.3f} ({fitted['calibration_method']}) "
                f"t2={fitted['routing']['chosen']} ({fitted['train_seconds']:.0f}s)"
            )

    baseline = _baseline(results)
    eligible = [result for result in results if _eligible(result, baseline)]
    best = max(eligible or results, key=lambda result: result[SELECTION_METRIC])
    if not eligible:
        print("Nenhum candidato cumpre a regra do campeão; mantendo o melhor por F1 macro.")
    version = mlflow.register_model(best["model_uri"], REGISTERED_MODEL)
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", version.version)
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "selection_metric", SELECTION_METRIC)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], MODEL_PATH)
    metadata = {
        "model_name": best["name"],
        "registered_model": REGISTERED_MODEL,
        "registered_version": int(version.version),
        "mlflow_run_id": best["run_id"],
        "metrics": {key: round(best[key], 4) for key in ("accuracy", "f1_macro", "f1_weighted")},
        "technical_accuracy": round(best["technical"]["accuracy"], 4),
        "calibration": {
            "method": best["calibration_method"],
            "ece_before": round(best["ece_before"], 4),
            "ece_after": round(best["ece_after"], 4),
        },
        "routing_top2_threshold": best["routing"]["chosen"],
        "labels": labels,
        "dataset": f"{DATASET_REPO}/{DATASET_FILE} (language={LANGUAGE}, target={TARGET})",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_classifier_report(results, best, baseline, labels, len(x_train), len(x_test), data, x_test, y_test)
    print(
        f"Melhor: {best['name']} ({SELECTION_METRIC}={best[SELECTION_METRIC]:.4f}) → "
        f"{REGISTERED_MODEL} v{version.version} (alias champion), exportado em {MODEL_PATH}"
    )
    return metadata


def _baseline(results: list[dict]) -> dict:
    """The model to beat: tfidf_logreg measured in this same run; else the champion of the last metadata file."""
    for result in results:
        if result["name"] == REFERENCE_MODEL:
            return {
                "name": REFERENCE_MODEL,
                "f1_macro": result["f1_macro"],
                "technical_accuracy": result["technical"]["accuracy"],
            }
    if MODEL_METADATA_PATH.exists():
        previous = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        return {
            "name": previous.get("model_name", REFERENCE_MODEL),
            "f1_macro": previous["metrics"]["f1_macro"],
            "technical_accuracy": previous.get("technical_accuracy", 0.0),
        }
    return {"name": REFERENCE_MODEL, "f1_macro": 0.0, "technical_accuracy": 0.0}


def trusted_types(model) -> list[str]:
    return sio.get_untrusted_types(data=sio.dumps(model))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", help="lista separada por vírgulas (padrão: todos)")
    args = parser.parse_args()
    train(args.models.split(",") if args.models else None)


if __name__ == "__main__":
    main()
