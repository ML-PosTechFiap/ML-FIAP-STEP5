"""Gate de regressão do retrieval offline: Recall@k, MRR e nDCG@k não podem cair abaixo do baseline versionado."""

from __future__ import annotations

import json

from src.rag import retrieval_eval as re_
from src.rag import retrieval_gate as gate


def _report(value: float = 0.8, questions: int = 55, systems=re_.SYSTEMS) -> dict:
    cell = {m: {"mean": value} for m in re_.METRICS}
    return {"k": 4, "split": {"test_after": questions}, "systems": {s: dict(cell) for s in systems}}


def test_retrieval_metrics_do_not_regress_below_committed_baseline() -> None:
    baseline = json.loads(gate.BASELINE_FILE.read_text(encoding="utf-8"))
    failures = gate.regressions(baseline, gate.measure(baseline["k"]))
    assert not failures, (
        "\n".join(failures) + "\nSe a mudança é intencional: `uv run python -m src.rag.retrieval_gate --update`"
    )


def test_gate_flags_drops_beyond_tolerance_but_not_gains_or_noise() -> None:
    assert gate.regressions(_report(0.8), _report(0.795)) == []
    assert gate.regressions(_report(0.8), _report(0.95)) == []
    assert len(gate.regressions(_report(0.8), _report(0.78))) == len(re_.SYSTEMS) * len(gate.GATED_METRICS)


def test_gate_flags_system_set_and_question_count_drift() -> None:
    assert any("systems" in f for f in gate.regressions(_report(systems=re_.SYSTEMS[:-1]), _report()))
    assert any("questions" in f for f in gate.regressions(_report(questions=55), _report(questions=50)))


def test_deltas_report_old_and_new_values() -> None:
    assert (re_.SYSTEMS[0], "mrr", 0.8, 0.7) in gate.deltas(_report(0.8), _report(0.7))
