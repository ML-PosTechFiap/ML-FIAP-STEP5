"""The drift experiment end to end: samples → degradation → monitored frames → Evidently reports."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import LANGUAGE, MODEL_PATH, RAW_CSV, SEED
from src.ml.preprocessing.dataset import build_dataset, load_processed
from src.monitoring.drift.degradation import DegradationConfig, degrade
from src.monitoring.drift.features import build_monitoring_frame
from src.monitoring.drift.sampling import disjoint_samples, test_split
from src.monitoring.reports.evidently_report import DriftSummary, run_report

FOREIGN_LANGUAGE = "de"
SINGLE_DEGRADATIONS = ("surge", "foreign", "truncate", "new_vocab", "noise")
DEFAULT_SAMPLE_SIZE = 780


@dataclass(frozen=True)
class ExperimentResult:
    main: DriftSummary
    control: DriftSummary
    per_degradation: dict[str, DriftSummary]
    config: DegradationConfig
    seed: int
    sample_size: int
    applied: list[str]
    split_mode: str = "random"


def load_foreign_pool(language: str = FOREIGN_LANGUAGE) -> pd.DataFrame:
    """Tickets of the same dataset in another language (German), used as the 'unexpected language' traffic."""
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} não encontrado. Rode: uv run python scripts/download_data.py")
    pool = build_dataset(pd.read_csv(RAW_CSV), language=language)
    return pool[["text", "label"]]


def run_experiment(
    out_dir: Path,
    seed: int = SEED,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    config: DegradationConfig | None = None,
    model_path: Path = MODEL_PATH,
    data: pd.DataFrame | None = None,
    foreign_pool: pd.DataFrame | None = None,
    single_steps: bool = True,
    groups: np.ndarray | None = None,
) -> ExperimentResult:
    """Writes drift_report.html (degraded) and drift_report_control.html (no degradation) under `out_dir`."""
    config = config or DegradationConfig()
    pipeline = joblib.load(model_path)
    data = load_processed() if data is None else data
    foreign_pool = load_foreign_pool() if foreign_pool is None else foreign_pool

    split_mode = "grouped" if groups is not None else "random"
    reference_raw, control_raw, current_raw = disjoint_samples(test_split(data, groups=groups), sample_size, seed)
    reference = build_monitoring_frame(reference_raw, pipeline)
    control = build_monitoring_frame(control_raw, pipeline)
    degraded_raw, applied = degrade(current_raw, foreign_pool, seed, config)
    degraded = build_monitoring_frame(degraded_raw, pipeline)

    main = run_report(reference, degraded, "Drift: dados degradados × referência", out_dir / "drift_report.html")
    control_summary = run_report(
        reference, control, "Controle: dados sem degradação × referência", out_dir / "drift_report_control.html"
    )
    per_degradation: dict[str, DriftSummary] = {}
    if single_steps:
        for step in SINGLE_DEGRADATIONS:
            only_raw, _ = degrade(current_raw, foreign_pool, seed, config, only=(step,))
            per_degradation[step] = run_report(reference, build_monitoring_frame(only_raw, pipeline), f"Somente {step}")
    return ExperimentResult(main, control_summary, per_degradation, config, seed, sample_size, applied, split_mode)


def result_to_json(result: ExperimentResult) -> str:
    payload = {
        "language": LANGUAGE,
        "seed": result.seed,
        "sample_size": result.sample_size,
        "split_mode": result.split_mode,
        "degradations": result.applied,
        "degradation_config": {k: v for k, v in vars(result.config).items() if k != "applied"},
        "main": result.main.to_dict(),
        "control": result.control.to_dict(),
        "single_degradation": {
            name: {
                "drifted_columns": s.drifted_columns,
                "drifted_count": s.drifted_count,
                "dataset_drift": s.dataset_drift,
            }
            for name, s in result.per_degradation.items()
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
