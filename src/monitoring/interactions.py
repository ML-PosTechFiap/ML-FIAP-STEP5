"""Reads the anonymous interaction log (src/observability/interactions.py) into a pandas frame for monitoring.

The reader keeps only the known keys: a line edited by hand, or written by another version, with an extra key such as
"question" never reaches the report, the HTML or MLflow. Lines that are not JSON objects are skipped and counted.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.observability.interactions import FIELDS
from src.observability.metrics import STAGES

NUMERIC_COLUMNS = [
    "char_count",
    "word_count",
    "uppercase_ratio",
    "symbol_ratio",
    "confidence",
    "best_score",
    "evidence_score",
    "chunks",
    "pii_count",
    "total_ms",
    *(f"ms_{stage}" for stage in STAGES),
]
CATEGORICAL_COLUMNS = ["status", "category", "reason", "routing_reason"]
# A request that did not get an answer from the manual: blocked by a guardrail, out of scope or not found.
REFUSAL_STATUSES = frozenset({"blocked", "out_of_scope", "not_found"})


_NOT_COLUMNS = {"stage_ms", "pii_types", "request_id", "llm", "feedback_vote", "feedback_reason"}


@dataclass(frozen=True)
class LoadedLog:
    frame: pd.DataFrame
    skipped_lines: int


def load_interactions(path: Path) -> LoadedLog:
    rows: list[dict] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not isinstance(raw, dict):
            skipped += 1
            continue
        if raw.get("feedback_vote") is not None:  # a vote line, not an interaction: it has no shape or latency
            continue
        row = {key: raw.get(key) for key in FIELDS if key not in _NOT_COLUMNS}
        stage_ms = raw.get("stage_ms") if isinstance(raw.get("stage_ms"), dict) else {}
        for stage in STAGES:
            row[f"ms_{stage}"] = stage_ms.get(stage)
        rows.append(row)
    frame = pd.DataFrame(
        rows,
        columns=[
            *(c for c in FIELDS if c not in _NOT_COLUMNS),
            *(f"ms_{s}" for s in STAGES),
        ],
    )
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].fillna("none").astype(str)
    frame = frame.sort_values("ts", kind="stable").reset_index(drop=True)
    return LoadedLog(frame=frame, skipped_lines=skipped)


def split_by_time(frame: pd.DataFrame, reference_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oldest rows are the reference, the newest are the current window (the log is already ordered by `ts`)."""
    if not 0 < reference_fraction < 1:
        raise ValueError("reference_fraction must be between 0 and 1 (exclusive).")
    cut = int(len(frame) * reference_fraction)
    return frame.iloc[:cut].reset_index(drop=True), frame.iloc[cut:].reset_index(drop=True)


def quality_summary(frame: pd.DataFrame) -> dict[str, float]:
    """Rates and latency percentiles of one window: what the dashboard of the drift job shows next to the drift."""
    total = len(frame)
    if total == 0:
        return {"rows": 0}

    def share(mask: pd.Series) -> float:
        return round(float(mask.mean()), 4)

    result: dict[str, float] = {
        "rows": total,
        "refusal_rate": share(frame["status"].isin(REFUSAL_STATUSES)),
        "blocked_rate": share(frame["status"] == "blocked"),
        "out_of_scope_rate": share(frame["status"] == "out_of_scope"),
        "not_found_rate": share(frame["status"] == "not_found"),
        "routed_rate": share(frame["status"] == "routed"),
        "answered_rate": share(frame["status"] == "answered"),
        "pii_rate": share(frame["pii_count"] > 0),
    }
    for column, label in (("total_ms", "latency_ms"), ("evidence_score", "evidence"), ("confidence", "confidence")):
        values = frame[column].dropna()
        if len(values):
            result[f"{label}_p50"] = round(float(np.percentile(values, 50)), 4)
            result[f"{label}_p95"] = round(float(np.percentile(values, 95)), 4)
    return result
