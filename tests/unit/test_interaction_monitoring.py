"""Interaction drift job: log reader, Evidently report, MLflow run and the script. Synthetic, seeded, offline."""

import json
import sys
import warnings

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.monitoring.interactions import load_interactions, quality_summary, split_by_time
from src.monitoring.reports import tracking
from src.monitoring.reports.interaction_report import MIN_VALUES, run_interaction_report
from src.observability.interactions import FIELDS

pytestmark = pytest.mark.filterwarnings("ignore")
STAGE_NAMES = ("input_guard", "triage", "retrieval", "generation", "output_guard")


def synthetic_rows(n: int, seed: int, drifted: bool, start: int = 0) -> list[dict]:
    """Interaction records. `drifted`: longer questions, weak evidence, many refusals, slower generation."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        refused = rng.random() < (0.55 if drifted else 0.08)
        chars = int(rng.normal(260 if drifted else 90, 25 if drifted else 20))
        evidence = float(np.clip(rng.normal(0.25 if drifted else 0.75, 0.08), 0, 1.5))
        status = "out_of_scope" if refused else "answered"
        rows.append(
            {
                "ts": f"2026-12-01T10:{(start + i) // 60:02d}:{(start + i) % 60:02d}+00:00",
                "request_id": f"r{start + i}",
                "status": status,
                "reason": "RETRIEVAL_OUT_OF_SCOPE" if refused else None,
                "category": "Technical Support" if rng.random() < 0.8 else "Billing and Payments",
                "confidence": float(np.clip(rng.normal(0.4 if drifted else 0.6, 0.1), 0, 1)),
                "to_rag": True,
                "routing_reason": "classifier",
                "best_score": evidence - 0.1,
                "evidence_score": evidence,
                "chunks": 4,
                "pii_count": int(rng.random() < 0.05),
                "pii_types": [],
                "char_count": max(chars, 5),
                "word_count": max(chars // 6, 1),
                "uppercase_ratio": float(np.clip(rng.normal(0.05, 0.02), 0, 1)),
                "symbol_ratio": float(np.clip(rng.normal(0.01, 0.005), 0, 1)),
                "total_ms": float(rng.normal(900 if drifted else 300, 40)),
                "stage_ms": {
                    stage: float(rng.normal(300 if drifted and stage == "generation" else 50, 5))
                    for stage in STAGE_NAMES
                },
                "llm": "offline:extractive-demo",
            }
        )
    return rows


def write_log(path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


@pytest.fixture()
def frames(tmp_path):
    path = tmp_path / "i.jsonl"
    write_log(path, synthetic_rows(150, 1, False) + synthetic_rows(150, 2, True, start=150))
    return load_interactions(path).frame


def test_reader_keeps_only_known_keys_and_skips_bad_lines(tmp_path):
    path = tmp_path / "i.jsonl"
    row = {**synthetic_rows(1, 1, False)[0], "question": "SECRET-QUESTION", "answer": "SECRET-ANSWER"}
    path.write_text(json.dumps(row) + "\nnot json\n[1, 2]\n\n", encoding="utf-8")
    loaded = load_interactions(path)
    assert loaded.skipped_lines == 2 and len(loaded.frame) == 1
    assert "question" not in loaded.frame.columns and "answer" not in loaded.frame.columns
    assert "SECRET" not in loaded.frame.to_json()
    assert set(loaded.frame.columns) >= {"status", "confidence", "ms_generation", "evidence_score"}
    assert set(FIELDS) >= {"status", "evidence_score"}


def test_split_by_time_puts_the_oldest_in_the_reference(frames):
    reference, current = split_by_time(frames, 0.5)
    assert len(reference) == 150 and len(current) == 150
    assert reference["ts"].max() <= current["ts"].min()
    with pytest.raises(ValueError):
        split_by_time(frames, 1.0)


def test_quality_summary_has_rates_and_percentiles(frames):
    reference, current = split_by_time(frames, 0.5)
    before, after = quality_summary(reference), quality_summary(current)
    assert after["refusal_rate"] > before["refusal_rate"] + 0.2
    assert after["latency_ms_p95"] > before["latency_ms_p95"] and before["rows"] == 150
    assert 0 <= before["pii_rate"] <= 1 and quality_summary(frames.iloc[0:0]) == {"rows": 0}


def test_report_flags_degraded_interactions_and_not_the_control(tmp_path):
    path = tmp_path / "i.jsonl"
    write_log(
        path,
        synthetic_rows(150, 1, False)
        + synthetic_rows(150, 2, True, start=150)
        + synthetic_rows(150, 3, False, start=300),
    )
    frame = load_interactions(path).frame
    reference, degraded, control = frame.iloc[:150], frame.iloc[150:300], frame.iloc[300:]
    warnings.simplefilter("ignore")
    bad = run_interaction_report(
        reference.reset_index(drop=True), degraded.reset_index(drop=True), "degraded", tmp_path / "bad.html"
    )
    ok = run_interaction_report(reference.reset_index(drop=True), control.reset_index(drop=True), "control")
    assert bad.dataset_drift and {"char_count", "evidence_score", "status", "total_ms"} <= set(bad.drifted_columns)
    assert not ok.dataset_drift and ok.drift_share < 0.2
    assert (tmp_path / "bad.html").stat().st_size > 1000
    assert bad.quality_current["refusal_rate"] > ok.quality_current["refusal_rate"]


def test_sparse_columns_are_skipped_not_tested(frames):
    sparse = frames.copy()
    sparse["best_score"] = np.nan
    sparse.loc[:2, "best_score"] = 0.5  # fewer than MIN_VALUES values
    reference, current = split_by_time(sparse, 0.5)
    summary = run_interaction_report(reference, current, "sparse")
    assert "best_score" in summary.skipped_columns and "best_score" not in {c.column for c in summary.columns}
    assert MIN_VALUES == 5


def test_script_logs_an_mlflow_run_and_no_text_reaches_the_outputs(tmp_path, monkeypatch, capsys):
    from scripts import monitor_interactions

    log = tmp_path / "i.jsonl"
    rows = synthetic_rows(120, 1, False) + synthetic_rows(120, 2, True, start=120)
    rows[0]["question"] = "SECRET-QUESTION how do I reset joao@example.com"  # a hand-edited line must not leak
    write_log(log, rows)
    monkeypatch.setattr(tracking, "MLFLOW_DIR", tmp_path / "mlflow")
    monkeypatch.setattr(tracking, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow' / 'm.db'}")
    monkeypatch.setattr(tracking, "MLFLOW_ARTIFACT_ROOT", (tmp_path / "mlflow" / "artifacts").as_uri())
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["monitor_interactions", "--log", str(log), "--out-dir", str(out)])
    monitor_interactions.main()

    printed = capsys.readouterr().out
    assert "DRIFT DO DATASET DETECTADO" in printed and "interaction-monitoring" in printed
    summary = json.loads((out / "interactions_summary.json").read_text())
    assert summary["dataset_drift"] is True and summary["rows_reference"] == 120 and summary["rows_current"] == 120
    for name in ("interactions_summary.json", "interactions_report.html"):
        content = (out / name).read_text(encoding="utf-8")
        assert "SECRET-QUESTION" not in content and "joao@example.com" not in content
    client = mlflow.MlflowClient(tracking.MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name("interaction-monitoring")
    run = client.search_runs([experiment.experiment_id])[0]
    assert (
        run.data.metrics["dataset_drift"] == 1.0
        and run.data.metrics["current_refusal_rate"] > run.data.metrics["reference_refusal_rate"]
    )
    assert run.data.metrics["drifted_columns"] >= 3
    assert {artifact.path for artifact in client.list_artifacts(run.info.run_id)} == {
        "interactions_report.html",
        "interactions_summary.json",
    }
    assert "SECRET" not in json.dumps({**run.data.params, **run.data.tags})


def test_script_refuses_too_few_interactions(tmp_path, monkeypatch):
    from scripts import monitor_interactions

    log = tmp_path / "i.jsonl"
    write_log(log, synthetic_rows(10, 1, False))
    monkeypatch.setattr(
        sys, "argv", ["monitor_interactions", "--log", str(log), "--out-dir", str(tmp_path), "--no-mlflow"]
    )
    with pytest.raises(SystemExit, match="Poucas interações"):
        monitor_interactions.main()
    monkeypatch.setattr(sys, "argv", ["monitor_interactions", "--log", str(tmp_path / "missing.jsonl")])
    with pytest.raises(SystemExit, match="Log não encontrado"):
        monitor_interactions.main()


def test_frame_is_a_dataframe(frames):
    assert isinstance(frames, pd.DataFrame) and frames["status"].isin(["answered", "out_of_scope"]).all()


def test_reader_skips_vote_lines(tmp_path):
    path = tmp_path / "log.jsonl"
    vote = {"ts": "2026-01-01T00:00:00+00:00", "request_id": "r1", "feedback_vote": "up", "category": "network"}
    path.write_text(json.dumps(vote) + "\n")
    loaded = load_interactions(path)
    assert len(loaded.frame) == 0 and loaded.skipped_lines == 0
    assert "feedback_vote" not in loaded.frame.columns and "feedback_reason" not in loaded.frame.columns
