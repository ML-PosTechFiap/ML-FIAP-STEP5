"""Trains and compares the triage models, tracking everything in the local MLflow.

Usage: uv run python -m src.ml.training.train [--models tfidf_logreg,tfidf_linearsvc]

Each candidate is one MLflow run (parameters, metrics, confusion matrix, per-class report and the model with its
signature). The best is registered in the local Model Registry (alias "champion") and exported to
models/trained/triage_model.joblib, which the API loads.

Honest evaluation: tickets of this dataset are templated, so the old random 80/20 split leaks near-duplicates into the
test. Every candidate is fitted TWICE: on the leak-free split (groups of near-duplicate tickets never cross train and
test or two CV folds; see dedup.py) and on the old random split. Reported, each with a 95% bootstrap interval:
(a) old split, (b) leak-free split, (c) the hard subset of (a) (nearest train ticket < 0.85), and the external set.
Calibration, the routing threshold and the champion use ONLY the development data (grouped cross-validation on the
leak-free train split): the champion is the best grouped-CV F1 macro that does not lower the CV technical accuracy of
the baseline. The test splits and the external set only measure.
"""

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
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
from src.ml.evaluation.external import EXTERNAL_PATH, load_external, overlap_with_train
from src.ml.evaluation.metrics import (
    bootstrap_metrics,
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
from src.ml.training.dedup import (
    DEDUP_THRESHOLD,
    group_stats,
    grouped_folds,
    grouped_holdout,
    leakage_check,
    nearest_similarity,
    similarity_groups,
)
from src.ml.training.embeddings import SentenceEmbedder
from src.ml.training.pipelines import TEXT_COLUMN, candidate_pipelines

SELECTION_METRIC = "cv_f1_macro_mean"  # development data only (grouped cross-validation of the train split)
REFERENCE_MODEL = "tfidf_logreg"


def setup_mlflow() -> str:
    # The uv.lock has two `torch` pins (CPU build on Linux, PyPI build elsewhere); MLflow's uv auto-detection then
    # fails its requirement de-duplication ("No module named pip"). Package capture is enough for the local registry.
    os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")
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
FIT_THREADS = max(1, min(os.cpu_count() or 1, 4))  # candidates are fitted side by side (see train())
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


def _crossfit_calibrated(oof, y_train, classes, method, groups=None) -> np.ndarray:
    """Calibrated probabilities for every train row from a calibrator that never saw that row (cross-fit): each
    fold is calibrated by a curve fitted on the OTHER folds of the out-of-fold probabilities. The routing threshold
    is chosen on these, not on the rows the final calibrator was fitted on."""
    result = np.zeros_like(oof)
    if groups is None:
        splits = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED + 1).split(oof, y_train)
    else:  # near-duplicates stay on one side, so the threshold is not chosen on leaked rows
        splits = grouped_folds(y_train, groups, CV_FOLDS, SEED + 1)
    for fit_rows, held_rows in splits:
        curve = ProbabilityCalibrator(method).fit(oof[fit_rows], y_train[fit_rows], classes)
        result[held_rows] = curve.transform(oof[held_rows])
    return result


def _pip_requirements() -> list[str]:
    """Declared by hand: letting MLflow infer them loads the model (and torch) in a subprocess, about a minute per
    candidate on a CI runner, which made the Docker build exceed the job timeout."""
    from importlib.metadata import PackageNotFoundError, version

    names = ("scikit-learn", "pandas", "numpy", "scipy", "joblib", "sentence-transformers", "skops")
    pins = []
    for name in names:
        try:
            pins.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            continue
    return pins


def _slug(label: str) -> str:
    return label.lower().replace(" ", "_")


def _fit_candidate(name, pipeline, x_train, y_train, x_test, y_test, labels, groups=None):
    """5-fold out-of-fold probabilities on TRAIN -> CV F1 macro + calibrator; then the final fit on the whole train.
    With `groups`, the folds (and the cross-fit of the threshold) never split a group of near-duplicates."""
    y_array = np.asarray(y_train)
    if groups is None:
        splits = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(x_train, y_train))
    else:
        splits = grouped_folds(y_array, groups, CV_FOLDS, SEED)
    started = time.perf_counter()
    oof = np.zeros((len(x_train), len(labels)))
    fold_f1 = []
    for fit_rows, val_rows in splits:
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
    oof_calibrated = _crossfit_calibrated(oof, y_array, classes, method, groups)
    oof_predictions = classes[oof.argmax(axis=1)]
    return {
        "name": name,
        "model": model,
        "predictions": predictions,
        "proba": calibrated_proba,
        "classes": classes,
        "oof_predictions": oof_predictions,
        "cv_technical_accuracy": float(
            (technical_binary(y_array, TECHNICAL_QUEUES) == technical_binary(oof_predictions, TECHNICAL_QUEUES)).mean()
        ),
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


def _external_evaluation(model, external, vectors, overlap, classes) -> dict:
    """Metrics on the external set (only its tickets independent of the train split), or why they are unavailable."""
    if external is None:
        return {"available": False, "reason": f"{EXTERNAL_PATH.name} not found or unreadable"}
    keep = overlap["keep"]
    base = {
        "n_total": len(external["texts"]) + external["n_invalid"],
        "n_invalid": external["n_invalid"],
        "n_excluded_same_hash": overlap["same_hash"],
        "n_excluded_too_similar": overlap["too_similar"],
        "similarity_limit": overlap["threshold"],
        "max_similarity_to_train": overlap["max_similarity"],
    }
    if not keep.any():
        return {"available": False, "reason": "no external ticket independent of the training data", **base}
    frame = pd.DataFrame({TEXT_COLUMN: np.asarray(external["texts"])[keep]})
    proba = model.predict_proba(frame)
    predictions = np.asarray(classes)[proba.argmax(axis=1)]
    kept_texts = np.asarray(external["texts"])[keep]
    # external tickets that are near-duplicates of each other form a group too (same rule as the dataset)
    external_groups = similarity_groups(np.asarray(vectors)[keep], kept_texts, DEDUP_THRESHOLD)
    return {
        "available": True,
        **base,
        **bootstrap_metrics(np.asarray(external["labels"])[keep], predictions, proba, classes, groups=external_groups),
    }


def _flat_evaluation(evaluation: dict) -> dict[str, float]:
    flat = {}
    for part, prefix in (
        ("old_split", "old"),
        ("leak_free", "leakfree"),
        ("hard_subset", "hard"),
        ("external", "external"),
    ):
        block = evaluation[part]
        if block.get("available", True):
            for metric in ("f1_macro", "accuracy", "ece"):
                for key in ("value", "low", "high"):
                    flat[f"{prefix}_{metric}_{key}"] = block[metric][key]
    return flat


def train(model_names: list[str] | None = None) -> dict:
    data = load_processed()
    texts = data[TEXT_COLUMN]
    vectors = SentenceEmbedder().transform(texts)
    groups = similarity_groups(vectors, texts, DEDUP_THRESHOLD)
    y_all = data["label"].to_numpy()
    train_rows, test_rows = grouped_holdout(y_all, groups)
    crossing = leakage_check(groups, train_rows, test_rows)  # measured, and the run stops if it is not 0
    if crossing:
        raise RuntimeError("Um grupo de quase-duplicatas cruza treino e teste.")
    x_train, x_test = data[[TEXT_COLUMN]].iloc[train_rows], data[[TEXT_COLUMN]].iloc[test_rows]
    y_train, y_test = data["label"].iloc[train_rows], data["label"].iloc[test_rows]
    # (a) the old random split, kept to show how much the leak inflated the score; (c) its hard subset
    x_old_train, x_old_test, y_old_train, y_old_test = train_test_split(
        data[[TEXT_COLUMN]], data["label"], test_size=TEST_SIZE, stratify=data["label"], random_state=SEED
    )
    old_nearest = nearest_similarity(vectors[x_old_test.index], vectors[x_old_train.index])
    hard = old_nearest < DEDUP_THRESHOLD
    old_groups = np.asarray(groups)[x_old_test.index]
    labels = sorted(data["label"].unique())
    external = load_external(EXTERNAL_PATH, labels)
    external_vectors = overlap = None
    if external is not None and external["texts"]:
        external_vectors = SentenceEmbedder().transform(pd.Series(external["texts"]))
        overlap = overlap_with_train(external["texts"], external_vectors, x_train[TEXT_COLUMN], vectors[train_rows])
    split_info = {
        "dedup_threshold": DEDUP_THRESHOLD,
        **group_stats(groups),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "n_old_train": len(x_old_train),
        "n_old_test": len(x_old_test),
        "n_hard_subset": int(hard.sum()),
        "groups_crossing_train_test": crossing,
    }
    experiment_id = setup_mlflow()
    candidates = candidate_pipelines(SEED)
    if model_names:
        candidates = {name: candidates[name] for name in model_names}

    # Fitting is the slow part (cross-validation + calibration + final fit, on both splits) and every fit is
    # independent: fixed seeds, embeddings already cached, no shared state. They run on threads; logging stays
    # sequential. Same numbers as a sequential run, up to float jitter between threads: F1 and the champion are
    # identical; the ECE moved at most ~1e-3 (4th decimal) in one non-champion. A fraction of the wall time (the
    # Docker build trains inside a 30 minute CI job).
    with ThreadPoolExecutor(max_workers=FIT_THREADS) as pool:
        pending = {
            name: (
                pool.submit(
                    _fit_candidate, name, clone(pipeline), x_old_train, y_old_train, x_old_test, y_old_test, labels
                ),
                pool.submit(
                    _fit_candidate, name, pipeline, x_train, y_train, x_test, y_test, labels, groups[train_rows]
                ),
            )
            for name, pipeline in candidates.items()
        }
        fits = {name: (old.result(), new.result()) for name, (old, new) in pending.items()}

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
                    "dedup_threshold": DEDUP_THRESHOLD,
                    "split": "grouped (StratifiedGroupKFold)",
                    "sklearn_version": sklearn.__version__,
                }
            )
            mlflow.log_params(_flat_params(pipeline))

            old, fitted = fits[name]
            classes = fitted["classes"]
            predictions = fitted["predictions"]
            metrics = classification_metrics(y_test, predictions)
            technical = technical_metrics(y_test, predictions, TECHNICAL_QUEUES)
            class_f1 = per_class_f1(y_test, predictions, labels)
            old_metrics = classification_metrics(y_old_test, old["predictions"])
            y_old = np.asarray(y_old_test)
            evaluation = {
                "old_split": bootstrap_metrics(y_old, old["predictions"], old["proba"], classes, groups=old_groups),
                "leak_free": bootstrap_metrics(
                    np.asarray(y_test), predictions, fitted["proba"], classes, groups=groups[test_rows]
                ),
                "hard_subset": bootstrap_metrics(
                    y_old[hard], old["predictions"][hard], old["proba"][hard], classes, groups=old_groups[hard]
                ),
                "external": _external_evaluation(fitted["model"], external, external_vectors, overlap, classes),
            }
            mlflow.log_metrics(
                {
                    **metrics,
                    "train_seconds": fitted["train_seconds"],
                    "f1_macro_raw": fitted["raw_f1_macro"],
                    "cv_f1_macro_mean": fitted["cv_f1_macro_mean"],
                    "cv_f1_macro_std": fitted["cv_f1_macro_std"],
                    "cv_technical_accuracy": fitted["cv_technical_accuracy"],
                    "ece_before": fitted["ece_before"],
                    "ece_after": fitted["ece_after"],
                    "technical_accuracy": technical["accuracy"],
                    "technical_f1": technical["f1_technical"],
                    "non_technical_f1": technical["f1_non_technical"],
                    "routing_top2_threshold": fitted["routing"]["chosen"],
                    **_flat_evaluation(evaluation),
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
                (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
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
            results.append(
                {
                    **fitted,
                    "run_id": run.info.run_id,
                    "sample": x_test.iloc[:5],
                    "pipeline": model,
                    "technical": technical,
                    "per_class_f1": class_f1,
                    "evaluation": evaluation,
                    "old": {**old_metrics, "predictions": old["predictions"]},
                    **metrics,
                }
            )
            print(
                f"{name:24s} (b) f1_macro={metrics['f1_macro']:.4f} (a) {old_metrics['f1_macro']:.4f} "
                f"(c) {evaluation['hard_subset']['f1_macro']['value']:.4f} | dev cv {fitted['cv_f1_macro_mean']:.4f}±"
                f"{fitted['cv_f1_macro_std']:.4f} tech_cv={fitted['cv_technical_accuracy']:.4f} "
                f"acc={metrics['accuracy']:.4f} ece {fitted['ece_before']:.3f}→{fitted['ece_after']:.3f} "
                f"({fitted['calibration_method']}) t2={fitted['routing']['chosen']} ({fitted['train_seconds']:.0f}s)"
            )

    baseline = _baseline(results)
    eligible = [result for result in results if _eligible(_dev_view(result), baseline)]
    best = max(eligible or results, key=lambda result: result[SELECTION_METRIC])
    old_best = max(results, key=lambda result: result["old"]["f1_macro"])
    if not eligible:
        print("Nenhum candidato cumpre a regra do campeão; mantendo o melhor por F1 macro na validação cruzada.")
    if old_best["name"] != best["name"]:
        print(f"O campeão muda: antes (split antigo) {old_best['name']}, agora (dev sem vazamento) {best['name']}.")
    # Only the champion is logged as an MLflow model: serializing a model costs about a minute on a CI runner,
    # and the other candidates keep their metrics, plots and reports in their runs.
    with mlflow.start_run(run_id=best["run_id"]):
        model = best["pipeline"]
        sample = best["sample"]
        signature = infer_signature(sample, model.predict(sample))
        # MLflow 3 stores sklearn models with skops (no arbitrary pickle): the types of this project and the
        # scikit-learn helpers off skops' default allow-list are declared here, computed from the object itself.
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=sample.iloc[:2],
            skops_trusted_types=trusted_types(model),
            pip_requirements=_pip_requirements(),
        )
    version = mlflow.register_model(info.model_uri, REGISTERED_MODEL)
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
        "metrics_split": "leak-free (grouped near-duplicates)",
        "cv_f1_macro_mean": round(best["cv_f1_macro_mean"], 4),
        "cv_technical_accuracy": round(best["cv_technical_accuracy"], 4),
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
    write_classifier_report(
        results,
        best,
        baseline,
        labels,
        split_info,
        y_test,
        old_best=old_best,
        old_nearest=old_nearest,
        y_old_test=y_old,
    )
    print(
        f"Melhor: {best['name']} ({SELECTION_METRIC}={best[SELECTION_METRIC]:.4f}) → "
        f"{REGISTERED_MODEL} v{version.version} (alias champion), exportado em {MODEL_PATH}"
    )
    return metadata


def _dev_view(result: dict) -> dict:
    """What the champion rule sees: development metrics only (grouped CV of the train split), never the test."""
    return {"f1_macro": result["cv_f1_macro_mean"], "technical": {"accuracy": result["cv_technical_accuracy"]}}


def _baseline(results: list[dict]) -> dict:
    """The model to beat: tfidf_logreg measured in this same run (development metrics); else the last metadata."""
    for result in results:
        if result["name"] == REFERENCE_MODEL:
            return {
                "name": REFERENCE_MODEL,
                "f1_macro": result["cv_f1_macro_mean"],
                "technical_accuracy": result["cv_technical_accuracy"],
            }
    if MODEL_METADATA_PATH.exists():
        previous = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        if "cv_f1_macro_mean" in previous:
            return {
                "name": previous.get("model_name", REFERENCE_MODEL),
                "f1_macro": previous["cv_f1_macro_mean"],
                "technical_accuracy": previous.get("cv_technical_accuracy", 0.0),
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
