"""Quality report: schema (against tests/fixtures/quality_report.sample.json), KPI math and determinism."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.config import EMBEDDING_MODEL
from src.rag import quality_report as qr

ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLE = ROOT / "tests" / "fixtures" / "quality_report.sample.json"


def shape(value):
    """The keys of every object, recursively (a list is described by its first item)."""
    if isinstance(value, dict):
        return {key: shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return [shape(value[0])] if value else []
    return type(value).__name__ if value is not None else None


def test_sample_fixture_is_a_valid_report_shape():
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert sample["schema_version"] == qr.SCHEMA_VERSION and sample["is_sample"] is True
    assert {"kpis", "datasets", "followup", "hard_cases", "threshold_sweep", "failures", "inputs"} <= set(sample)
    assert all(
        {"id", "dataset", "label", "value", "n", "ci95", "unit", "target", "status"} <= set(item)
        for item in sample["kpis"]
    )
    assert {item["reason"] for item in sample["failures"]} <= set(sample["failure_reasons"])
    assert all(len(item["sha256"]) == 64 for item in sample["inputs"])


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [1, 1, 0, 1, 0, 1, 1, 1, 0, 1]
    first = qr.bootstrap_ci(values, 2000, 0, 0.95)
    assert first == qr.bootstrap_ci(values, 2000, 0, 0.95)
    assert first[0] <= 0.7 <= first[1]
    assert qr.bootstrap_ci([1], 2000, 0, 0.95) is None


def test_kpi_status_follows_the_target_and_always_carries_n():
    passing = qr.kpi("answer_hit", "d", "x", [1, 1, 1, 0], 100, 0, 0.95)
    assert passing["status"] == "pass" and passing["n"] == 4 and passing["value"] == 0.75
    failing = qr.kpi("answer_hit", "d", "x", [1, 0, 0, 0], 100, 0, 0.95)
    assert failing["status"] == "fail"
    assert qr.kpi("out_of_scope_answered", "d", "x", [0, 0], 100, 0, 0.95)["status"] == "pass"
    assert qr.kpi("out_of_scope_answered", "d", "x", [0, 1], 100, 0, 0.95)["status"] == "fail"
    assert qr.kpi("mrr", "d", "x", [0.5], 100, 0, 0.95, ci=False)["status"] == "info"
    assert qr.kpi("mrr", "d", "x", [0.5], 100, 0, 0.95, ci=False)["ci95"] is None


def frame(rows):
    return pd.DataFrame(
        rows, columns=["group", "question", "expected_page", "rank", "relevance", "refused", "answer_hit", "status"]
    )


def test_failures_have_id_category_and_one_reason_each():
    data = frame(
        [
            ("manual", "ok", 3, 1, 0.9, False, True, "answered"),
            ("manual", "refused one", 3, None, 0.2, True, False, "out_of_scope"),
            ("manual", "wrong page", 3, None, 0.8, False, False, "answered"),
            ("manual", "no terms", 3, 2, 0.8, False, False, "answered"),
            ("out_of_scope", "foreign", None, None, 0.7, False, None, None),
            ("out_of_scope", "foreign refused", None, None, 0.1, True, None, None),
        ]
    )
    failures = qr.question_failures("set", data, 4)
    assert [(item["id"], item["reason"]) for item in failures] == [
        ("set:1", "refused_by_relevance"),
        ("set:2", "page_not_in_top_k"),
        ("set:3", "answer_lacks_terms"),
        ("set:4", "answered_out_of_scope"),
    ]
    assert all(item["reason"] in qr.FAILURE_REASONS and item["category"] for item in failures)


def test_sweep_and_dataset_block_count_only_the_right_groups():
    data = frame(
        [
            ("manual", "a", 1, 1, 0.9, False, True, "answered"),
            ("manual", "b", 1, 2, 0.4, True, False, "out_of_scope"),
            ("out_of_scope", "c", None, None, 0.3, True, None, None),
        ]
    )
    block = qr.dataset_block(data, 4)
    assert (block["n_manual"], block["n_out_of_scope"]) == (2, 1)
    assert block["metrics"]["answer_hit"] == 0.5 and block["metrics"]["correct_refusal"] == 1.0
    sweep = qr.sweep_block("set", data, 0.45)
    row = next(item for item in sweep["rows"] if item["threshold"] == 0.45)
    assert (row["n_in_scope"], row["n_out_of_scope"], row["false_refusal"], row["correct_refusal"]) == (2, 1, 0.5, 1.0)


def test_markdown_and_write_report(tmp_path):
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    json_path, md_path = qr.write_report(sample, tmp_path / "out")
    assert json.loads(json_path.read_text(encoding="utf-8")) == sample
    text = md_path.read_text(encoding="utf-8")
    assert "## KPIs" in text and "answer_hit" in text and "## Falhas" in text


def test_write_report_keeps_the_previous_report(tmp_path):
    out = tmp_path / "out"
    first = json.loads(SAMPLE.read_text(encoding="utf-8"))
    qr.write_report(first, out)
    assert not (out / "previous.json").exists()
    second = {**first, "generated_at": "2030-01-01T00:00:00Z"}
    qr.write_report(second, out)
    assert json.loads((out / "previous.json").read_text(encoding="utf-8")) == first
    assert json.loads((out / "report.json").read_text(encoding="utf-8")) == second


def test_first_run_has_no_previous_and_no_temp_files_are_left(tmp_path):
    out = tmp_path / "out"
    qr.write_report(json.loads(SAMPLE.read_text(encoding="utf-8")), out)
    assert not (out / "previous.json").exists()
    assert sorted(path.name for path in out.iterdir()) == ["report.json", "report.md"]


def test_an_invalid_report_is_not_copied_to_previous(tmp_path):
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    for broken in ("{not json", "[]", json.dumps({"kpis": []})):
        out = tmp_path / f"out{abs(hash(broken))}"
        out.mkdir()
        (out / "report.json").write_text(broken, encoding="utf-8")
        qr.write_report(sample, out)
        assert not (out / "previous.json").exists()
        assert json.loads((out / "report.json").read_text(encoding="utf-8")) == sample
    # an older valid previous.json survives a run whose predecessor was invalid
    (out / "previous.json").write_text(json.dumps(sample), encoding="utf-8")
    (out / "report.json").write_text("{not json", encoding="utf-8")
    qr.write_report({**sample, "generated_at": "2031-01-01T00:00:00Z"}, out)
    assert json.loads((out / "previous.json").read_text(encoding="utf-8")) == sample


def test_the_rotation_is_atomic_a_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    target = tmp_path / "previous.json"
    target.write_text("old", encoding="utf-8")

    def boom(*_):
        raise OSError("disk full")

    monkeypatch.setattr(qr.os, "replace", boom)
    with pytest.raises(OSError):
        qr.atomic_write(target, b"new")
    assert target.read_text(encoding="utf-8") == "old"
    assert [path.name for path in tmp_path.iterdir()] == ["previous.json"]  # the temp file is cleaned up


def test_written_files_are_readable_by_other_users_and_keep_an_existing_mode(tmp_path):
    out = tmp_path / "out"
    old = os.umask(0o022)
    try:
        qr.write_report(json.loads(SAMPLE.read_text(encoding="utf-8")), out)
        qr.write_report(json.loads(SAMPLE.read_text(encoding="utf-8")), out)  # also creates previous.json
        for name in ("report.json", "report.md", "previous.json"):
            assert (out / name).stat().st_mode & 0o777 == 0o644, name
        (out / "report.json").chmod(0o664)  # a mode set by the operator survives the next run
        qr.write_report(json.loads(SAMPLE.read_text(encoding="utf-8")), out)
        assert (out / "report.json").stat().st_mode & 0o777 == 0o664
    finally:
        os.umask(old)


def test_sweep_without_in_scope_questions_has_no_null_rows():
    frame = pd.DataFrame({"group": ["out_of_scope"], "relevance": [0.1]})
    assert qr.sweep_block("x", frame, 0.3)["rows"] == []


def _model_is_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(EMBEDDING_MODEL, "config.json"), str)
    except Exception:  # noqa: BLE001 - any problem means "not available here"
        return False


@pytest.mark.skipif(not _model_is_cached(), reason="embedding model not in the local cache")
def test_two_runs_give_the_same_json_but_for_the_timestamp_and_match_the_sample_schema():
    """Subprocess: torch and FAISS in the test process can crash on some machines (see test_chat_quality)."""
    script = (
        "import json\nfrom src.rag.quality_report import build_report\n"
        "print('REPORTS=' + json.dumps([build_report(), build_report()]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT)},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("REPORTS="))
    first, second = json.loads(line.removeprefix("REPORTS="))
    first.pop("generated_at"), second.pop("generated_at")
    assert first == second
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    sample.pop("generated_at")
    assert shape(first) == shape({**sample, "is_sample": False}) or set(first) == set(sample)
    assert {item["name"] for item in first["inputs"]} >= {"internal65", "followup", "manual"}
    assert all(kpi_item["n"] > 0 for kpi_item in first["kpis"])


def test_a_missing_holdout_is_an_error_and_skipping_it_is_recorded(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="--no-holdout"):
        qr.build_report(tmp_path / "nope.json")
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    skipped = qr.SKIPPED_HOLDOUT_INPUT
    sample["inputs"] = [skipped if item["name"] == "holdout90" else item for item in sample["inputs"]]
    assert "IGNORADO" in qr.to_markdown(sample)


def test_the_versioned_holdout_exists_and_is_the_default():
    assert qr.DEFAULT_HOLDOUT == ROOT / "data" / "eval" / "holdout90.json"
    questions = json.loads(qr.DEFAULT_HOLDOUT.read_text(encoding="utf-8"))
    assert len(questions) == 90
    assert {item["group"] for item in questions} == {"manual", "out_of_scope", "not_technical"}
