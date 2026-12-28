"""Avaliação de recuperação offline: métricas, grupos sem vazamento e proteção contra regressão do baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.rag import retrieval_eval as re_
from src.rag.retrieval_eval import GoldQuestion

ROOT = Path(__file__).resolve().parent.parent
# Piso fixo e versionado (nDCG@4 do baseline em 2026-12-28 = 0,741): protege mesmo se o JSON for regenerado pior.
BASELINE_NDCG_FLOOR = 0.70
REPORT = ROOT / "docs" / "retrieval-eval.json"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return re_.build_demo_index(tmp_path_factory.mktemp("manual"))


def test_metrics_known_values() -> None:
    m = re_.metrics_at_k([5, 1, 2, 3], {1, 2}, k=3)
    assert m["hit"] == 1.0 and m["mrr"] == 0.5 and m["recall"] == 1.0
    ideal = 1 + 1 / np.log2(3)
    assert m["ndcg"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(4)) / ideal)
    miss = re_.metrics_at_k([7, 8, 9], {1}, k=3)
    assert miss == {"recall": 0.0, "hit": 0.0, "mrr": 0.0, "ndcg": 0.0}


def test_near_duplicate_questions_share_a_group_and_are_removed_from_test() -> None:
    dev = [GoldQuestion("What is the speed of the WAN port?", 3)]
    test = [GoldQuestion("What is the speed of the WAN port please?", 3), GoldQuestion("Where is the reset button?", 4)]
    assert re_.leakage_count(dev, test) == 1
    kept, audit = re_.split_without_leakage(dev, test)
    assert [q.question for q in kept] == ["Where is the reset button?"] and audit["dropped"] == 1
    assert re_.leakage_count(dev, kept) == 0


def test_group_bootstrap_resamples_whole_groups() -> None:
    values = np.array([[1.0], [1.0], [0.0], [0.0]])
    one_group = re_.group_bootstrap(values, np.array([0, 0, 0, 0]), n_boot=50)
    assert np.allclose(one_group, 0.5)  # a single group is always resampled whole
    per_row = re_.group_bootstrap(values, np.array([0, 1, 2, 3]), n_boot=200)
    assert per_row.min() < 0.5 < per_row.max()  # independent rows vary


def test_hybrid_ranking_matches_the_production_search(index) -> None:
    for q in re_.load_gold()[:20]:
        production = [int(h.document.metadata["chunk_id"]) for h in index.search(q.question, k=4)]
        assert re_.rank(index, q.question, "hybrid_rrf")[:4] == production


def test_gold_has_no_leakage_with_dev() -> None:
    gold = re_.load_gold()
    assert len(gold) >= 50
    kept, audit = re_.split_without_leakage(re_.dev_questions(), gold)
    assert re_.leakage_count(re_.dev_questions(), kept) == 0 and audit["test_after"] == len(kept)


def test_baseline_does_not_regress_and_matches_the_committed_report(index) -> None:
    """Quem mudar o retriever roda o comando e commita docs/retrieval-eval.json (números = os da doc)."""
    committed = json.loads(REPORT.read_text(encoding="utf-8"))
    fresh = re_.run(index, committed["k"])
    assert fresh["split"]["groups_crossing_dev_test"] == 0
    for system in re_.SYSTEMS:
        for metric in re_.METRICS:
            assert fresh["systems"][system][metric]["mean"] == pytest.approx(
                committed["systems"][system][metric]["mean"], abs=1e-3
            ), f"{system}.{metric} mudou: rode `python -m src.rag.retrieval_eval --write docs/retrieval-eval.json`"
    # piso: o baseline de produção não pode piorar além do IC do relatório
    assert fresh["systems"][re_.BASELINE]["ndcg"]["mean"] >= BASELINE_NDCG_FLOOR
