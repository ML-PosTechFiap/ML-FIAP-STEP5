"""Gate de regressão do retrieval offline: Recall@k, MRR e nDCG@k não podem cair abaixo do baseline versionado."""

from __future__ import annotations

import json

from src.rag import retrieval_gate as gate


def test_retrieval_metrics_do_not_regress_below_committed_baseline() -> None:
    baseline = json.loads(gate.BASELINE_FILE.read_text(encoding="utf-8"))
    failures = gate.regressions(baseline, gate.measure(baseline["k"]))
    assert not failures, (
        "\n".join(failures) + "\nSe a mudança é intencional: `uv run python -m src.rag.retrieval_gate --update`"
    )


def test_gate_flags_a_drop_beyond_tolerance_but_not_gains_or_noise() -> None:
    base = {"k": 4, "tolerance": 0.01, "systems": {"s": {"recall": 0.8, "mrr": 0.7, "ndcg": 0.75}}}
    ok = {"systems": {"s": {"recall": 0.795, "mrr": 0.9, "ndcg": 0.75}}}
    bad = {"systems": {"s": {"recall": 0.8, "mrr": 0.68, "ndcg": 0.75}}}
    assert gate.regressions(base, ok) == []
    assert len(gate.regressions(base, bad)) == 1 and "s.mrr" in gate.regressions(base, bad)[0]
