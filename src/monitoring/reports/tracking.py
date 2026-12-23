"""Logs the drift runs in MLflow (experiment `drift-monitoring`): metrics per column + the HTML as an artifact."""

import re
from pathlib import Path

import mlflow

from src.config import MLFLOW_ARTIFACT_ROOT, MLFLOW_DIR, MLFLOW_TRACKING_URI
from src.monitoring.reports.evidently_report import DriftSummary

EXPERIMENT = "drift-monitoring"
INTERACTION_EXPERIMENT = "interaction-monitoring"


def _setup(name: str = EXPERIMENT) -> str:
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        return mlflow.create_experiment(name, artifact_location=MLFLOW_ARTIFACT_ROOT)
    return experiment.experiment_id


def log_summary(run_name: str, summary: DriftSummary, params: dict, artifacts: list[Path]) -> str:
    """One MLflow run per report. Returns the run id."""
    with mlflow.start_run(experiment_id=_setup(), run_name=run_name) as run:
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metric("drifted_columns", summary.drifted_count)
        mlflow.log_metric("drift_share", summary.drift_share)
        mlflow.log_metric("dataset_drift", float(summary.dataset_drift))
        for column in summary.columns:
            name = re.sub(r"[^0-9a-zA-Z_]", "_", column.column)
            mlflow.log_metric(f"score_{name}", column.score)
            mlflow.log_metric(f"drifted_{name}", float(column.drifted))
        if summary.reference_scores and summary.current_scores:
            for label, scores in (("reference", summary.reference_scores), ("current", summary.current_scores)):
                mlflow.log_metric(f"{label}_accuracy", scores.accuracy)
                mlflow.log_metric(f"{label}_f1_macro", scores.f1_macro)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return run.info.run_id


def log_interaction_summary(run_name: str, summary, params: dict, artifacts: list[Path]) -> str:
    """One MLflow run for an interaction report (experiment `interaction-monitoring`). Returns the run id."""
    with mlflow.start_run(experiment_id=_setup(INTERACTION_EXPERIMENT), run_name=run_name) as run:
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metric("rows_reference", summary.rows_reference)
        mlflow.log_metric("rows_current", summary.rows_current)
        mlflow.log_metric("drifted_columns", summary.drifted_count)
        mlflow.log_metric("drift_share", summary.drift_share)
        mlflow.log_metric("dataset_drift", float(summary.dataset_drift))
        for column in summary.columns:
            name = re.sub(r"[^0-9a-zA-Z_]", "_", column.column)
            mlflow.log_metric(f"score_{name}", column.score)
            mlflow.log_metric(f"drifted_{name}", float(column.drifted))
        for label, values in (("reference", summary.quality_reference), ("current", summary.quality_current)):
            for key, value in values.items():
                mlflow.log_metric(f"{label}_{key}", float(value))
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return run.info.run_id
