"""Evidently reports (API of evidently 0.7: Report / Dataset / DataDefinition, presets from evidently.presets).

One report = data drift of every monitored column (descriptors, predicted category, confidence and the label) +
classification quality of the model, reference × current. `summarize` turns the result into plain numbers so the
script, the tests and MLflow do not depend on the HTML.
"""

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.monitoring.drift.features import (
    DESCRIPTOR_COLUMNS,
    MODEL_COLUMNS,
    MONITORED_COLUMNS,
    TARGET_COLUMN,
)

with warnings.catch_warnings():  # evidently ships a regex docstring that triggers a SyntaxWarning on import
    warnings.simplefilter("ignore")
    from evidently import DataDefinition, Dataset, MulticlassClassification, Report
    from evidently.presets import ClassificationPreset, DataDriftPreset

NUMERICAL = [*DESCRIPTOR_COLUMNS, "confidence"]
CATEGORICAL = ["predicted_category", TARGET_COLUMN]
DRIFT_SHARE = 0.5  # the dataset is "drifted" when at least this share of the columns drifted (Evidently default)


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    method: str
    score: float
    threshold: float
    drifted: bool


@dataclass(frozen=True)
class ClassificationScores:
    accuracy: float
    f1_macro: float


@dataclass(frozen=True)
class DriftSummary:
    title: str
    rows_reference: int
    rows_current: int
    columns: list[ColumnDrift]
    drifted_count: int
    drift_share: float
    dataset_drift: bool
    reference_scores: ClassificationScores | None
    current_scores: ClassificationScores | None

    @property
    def drifted_columns(self) -> list[str]:
        return [item.column for item in self.columns if item.drifted]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["drifted_columns"] = self.drifted_columns
        return data


def _dataset(frame: pd.DataFrame) -> Dataset:
    definition = DataDefinition(
        numerical_columns=NUMERICAL,
        categorical_columns=CATEGORICAL,
        classification=[MulticlassClassification(target=TARGET_COLUMN, prediction_labels="predicted_category")],
    )
    return Dataset.from_pandas(frame[MONITORED_COLUMNS], data_definition=definition)


def build_report() -> Report:
    return Report(
        [
            DataDriftPreset(columns=[*NUMERICAL, *MODEL_COLUMNS[:1], TARGET_COLUMN], drift_share=DRIFT_SHARE),
            ClassificationPreset(),
        ],
        include_tests=False,
    )


def _is_drifted(method: str, score: float, threshold: float) -> bool:
    # p-value tests (K-S, chi-square) flag drift when the p-value is BELOW the threshold; distances flag it above.
    return score < threshold if "p_value" in method else score > threshold


def summarize(snapshot, title: str, reference: pd.DataFrame, current: pd.DataFrame) -> DriftSummary:
    payload = snapshot.dict()
    columns: list[ColumnDrift] = []
    count = 0
    for item in payload["metrics"]:
        kind = item["config"]["type"].rsplit(":", 1)[-1]
        if kind == "ValueDrift":
            config = item["config"]
            method, threshold = config["method"], float(config["threshold"])
            score = float(item["value"])
            columns.append(
                ColumnDrift(config["column"], method, score, threshold, _is_drifted(method, score, threshold))
            )
        elif kind == "DriftedColumnsCount":
            count = int(item["value"]["count"])
    drifted = sum(column.drifted for column in columns)
    if drifted != count:
        raise RuntimeError(f"Contagem inconsistente com o Evidently: {drifted} != {count}.")
    share = drifted / len(columns) if columns else 0.0
    return DriftSummary(
        title=title,
        rows_reference=len(reference),
        rows_current=len(current),
        columns=columns,
        drifted_count=drifted,
        drift_share=share,
        dataset_drift=share >= DRIFT_SHARE,
        reference_scores=_scores(reference),
        current_scores=_scores(current),
    )


def _scores(frame: pd.DataFrame) -> ClassificationScores:
    from sklearn.metrics import accuracy_score, f1_score

    truth, predicted = frame[TARGET_COLUMN], frame["predicted_category"]
    return ClassificationScores(
        accuracy=float(accuracy_score(truth, predicted)),
        f1_macro=float(f1_score(truth, predicted, average="macro", zero_division=0)),
    )


def run_report(
    reference: pd.DataFrame, current: pd.DataFrame, title: str, html_path: Path | None = None
) -> DriftSummary:
    """Runs the report, optionally saves the HTML, and returns the numbers."""
    snapshot = build_report().run(_dataset(current), _dataset(reference))
    snapshot.set_name(title)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
    return summarize(snapshot, title, reference, current)
