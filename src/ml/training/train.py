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
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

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
    TEST_SIZE,
)
from src.ml.evaluation.metrics import (
    classification_metrics,
    per_class_f1,
    save_classification_report,
    save_confusion_matrix,
)
from src.ml.preprocessing.dataset import load_processed
from src.ml.training.pipelines import TEXT_COLUMN, candidate_pipelines

SELECTION_METRIC = "f1_macro"
SKOPS_TRUSTED_TYPES = ["sklearn.calibration._CalibratedClassifier", "sklearn.calibration._SigmoidCalibration"]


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
                    "sklearn_version": sklearn.__version__,
                }
            )
            mlflow.log_params(_flat_params(pipeline))

            started = time.perf_counter()
            pipeline.fit(x_train, y_train)
            train_seconds = time.perf_counter() - started
            predictions = pipeline.predict(x_test)
            metrics = classification_metrics(y_test, predictions)
            metrics["train_seconds"] = train_seconds
            mlflow.log_metrics(metrics)
            mlflow.log_metrics(
                {
                    f"f1_{label.lower().replace(' ', '_')}": value
                    for label, value in per_class_f1(y_test, predictions, labels).items()
                }
            )

            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                save_confusion_matrix(y_test, predictions, labels, folder / "confusion_matrix.png", f"{name} — teste")
                save_classification_report(y_test, predictions, labels, folder / "classification_report.txt")
                (folder / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
                mlflow.log_artifacts(tmp, artifact_path="evaluation")

            sample = x_test.iloc[:5]
            signature = infer_signature(sample, pipeline.predict(sample))
            # MLflow 3 stores sklearn models with skops (no arbitrary pickle); the calibration helpers of
            # scikit-learn itself are not on skops' default allow-list, so they are declared here.
            info = mlflow.sklearn.log_model(
                pipeline,
                name="model",
                signature=signature,
                input_example=sample.iloc[:2],
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )
            results.append(
                {"name": name, "run_id": run.info.run_id, "model_uri": info.model_uri, "pipeline": pipeline, **metrics}
            )
            print(
                f"{name:22s} accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f} "
                f"f1_weighted={metrics['f1_weighted']:.4f} ({train_seconds:.1f}s)"
            )

    best = max(results, key=lambda result: result[SELECTION_METRIC])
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
        "labels": labels,
        "dataset": f"{DATASET_REPO}/{DATASET_FILE} (language={LANGUAGE}, target={TARGET})",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Melhor: {best['name']} ({SELECTION_METRIC}={best[SELECTION_METRIC]:.4f}) → "
        f"{REGISTERED_MODEL} v{version.version} (alias champion), exportado em {MODEL_PATH}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", help="lista separada por vírgulas (padrão: todos)")
    args = parser.parse_args()
    train(args.models.split(",") if args.models else None)


if __name__ == "__main__":
    main()
