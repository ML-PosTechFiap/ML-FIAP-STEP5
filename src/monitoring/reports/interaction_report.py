"""Evidently drift report over the interaction log (stage 4): did the questions, the scores or the refusals change?

Reference = older interactions, current = newer ones. The columns are numbers and codes only (see
src/observability/interactions.py): question shape, classifier confidence, retrieval scores, latency per stage,
status, reason and category. Same Evidently API as evidently_report.py.
"""

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.monitoring.interactions import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, quality_summary
from src.monitoring.reports.evidently_report import DRIFT_SHARE, ColumnDrift, _is_drifted

with warnings.catch_warnings():  # evidently ships a regex docstring that triggers a SyntaxWarning on import
    warnings.simplefilter("ignore")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

MIN_VALUES = 5  # a column is tested only when both windows have at least this many non-empty values


@dataclass(frozen=True)
class InteractionSummary:
    title: str
    rows_reference: int
    rows_current: int
    columns: list[ColumnDrift]
    skipped_columns: list[str]
    drifted_count: int
    drift_share: float
    dataset_drift: bool
    quality_reference: dict[str, float]
    quality_current: dict[str, float]

    @property
    def drifted_columns(self) -> list[str]:
        return [item.column for item in self.columns if item.drifted]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["drifted_columns"] = self.drifted_columns
        return data


def _usable(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric, categorical, skipped = [], [], []
    for column in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]:
        enough = reference[column].notna().sum() >= MIN_VALUES and current[column].notna().sum() >= MIN_VALUES
        if not enough:
            skipped.append(column)
        elif column in NUMERIC_COLUMNS:
            numeric.append(column)
        else:
            categorical.append(column)
    return numeric, categorical, skipped


def run_interaction_report(
    reference: pd.DataFrame, current: pd.DataFrame, title: str, html_path: Path | None = None
) -> InteractionSummary:
    numeric, categorical, skipped = _usable(reference, current)
    if not numeric and not categorical:
        raise ValueError("Poucas interações para comparar: nenhuma coluna tem valores suficientes nas duas janelas.")
    columns = [*numeric, *categorical]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    report = Report([DataDriftPreset(columns=columns, drift_share=DRIFT_SHARE)], include_tests=False)
    snapshot = report.run(
        Dataset.from_pandas(current[columns], data_definition=definition),
        Dataset.from_pandas(reference[columns], data_definition=definition),
    )
    snapshot.set_name(title)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
    return _summarize(snapshot, title, reference, current, skipped)


def _summarize(snapshot, title: str, reference: pd.DataFrame, current: pd.DataFrame, skipped: list[str]):
    found: list[ColumnDrift] = []
    count = 0
    for item in snapshot.dict()["metrics"]:
        kind = item["config"]["type"].rsplit(":", 1)[-1]
        if kind == "ValueDrift":
            config = item["config"]
            method, threshold, score = config["method"], float(config["threshold"]), float(item["value"])
            found.append(ColumnDrift(config["column"], method, score, threshold, _is_drifted(method, score, threshold)))
        elif kind == "DriftedColumnsCount":
            count = int(item["value"]["count"])
    drifted = sum(column.drifted for column in found)
    if drifted != count:
        raise RuntimeError(f"Contagem inconsistente com o Evidently: {drifted} != {count}.")
    share = drifted / len(found) if found else 0.0
    return InteractionSummary(
        title=title,
        rows_reference=len(reference),
        rows_current=len(current),
        columns=found,
        skipped_columns=skipped,
        drifted_count=drifted,
        drift_share=share,
        dataset_drift=share >= DRIFT_SHARE,
        quality_reference=quality_summary(reference),
        quality_current=quality_summary(current),
    )
