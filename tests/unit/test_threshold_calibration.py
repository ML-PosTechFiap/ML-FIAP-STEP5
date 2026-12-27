"""Calibração do limiar de relevância: métricas exatas em caso sintético, seleção só no dev, regra de decisão."""

import json

import pandas as pd
import pytest

from src.config import EVIDENCE_THRESHOLD
from src.rag import threshold_calibration as tc


def frame(rows):
    """rows: (label, relevance, rank, foreign, split)"""
    return pd.DataFrame(
        [
            {
                "question": f"q{i}",
                "label": lab,
                "split": s,
                "kind": "",
                "expected_page": 1 if lab == "answerable" else None,
                "rank": r,
                "relevance": rel,
                "foreign_product": f,
            }
            for i, (lab, rel, r, f, s) in enumerate(rows)
        ]
    )


SYNTH = frame(
    [
        ("answerable", 0.80, 1, False, "dev"),
        ("answerable", 0.50, 2, False, "dev"),
        ("answerable", 0.40, 1, False, "dev"),
        ("answerable", 0.70, None, False, "dev"),  # answered but wrong page
        ("unanswerable", 0.45, None, False, "dev"),  # exactly at 0.45: answered (>=)
        ("unanswerable", 0.20, None, False, "dev"),
        ("unanswerable", 0.90, None, True, "dev"),  # foreign product: refused whatever the score
    ]
)


def test_exact_metrics_at_045():
    m = tc.metrics_at(SYNTH, 0.45)
    # answered: q0, q1, q3 (answerable), q4 (unanswerable at the threshold); refused: q2, q5, q6
    assert m["answer_recall"] == pytest.approx(3 / 4)
    assert m["abstain_recall"] == pytest.approx(2 / 3)
    assert m["answer_precision"] == pytest.approx(2 / 4)  # q0, q1 good; q3 wrong page; q4 unanswerable
    assert m["abstain_precision"] == pytest.approx(2 / 3)  # q2 is answerable and was refused
    assert m["balanced_accuracy"] == pytest.approx((3 / 4 + 2 / 3) / 2)


def test_raw_score_is_not_rounded():
    rows = frame([("answerable", 0.44996, 1, False, "dev"), ("unanswerable", 0.1, None, False, "dev")])
    assert tc.metrics_at(rows, 0.45)["answer_recall"] == 0.0  # 0.44996 would round to 0.45 and be answered


def test_retrieval_metrics_ignore_threshold():
    r = tc.retrieval_metrics(SYNTH)
    assert r["hit_at_1"] == pytest.approx(2 / 4)
    assert r["hit_at_k"] == pytest.approx(3 / 4)
    assert r["mrr"] == pytest.approx((1 + 0.5 + 1 + 0) / 4)


def test_bootstrap_is_reproducible_and_brackets_point():
    first = tc.bootstrap_metrics(SYNTH, 0.45, resamples=500)
    again = tc.bootstrap_metrics(SYNTH, 0.45, resamples=500)
    assert first == again
    for _point, low, high in first.values():
        assert low <= high
    assert first["balanced_accuracy"][0] == pytest.approx(tc.metrics_at(SYNTH, 0.45)["balanced_accuracy"])


def test_paired_diff_identical_thresholds_is_zero_and_empty_rejected():
    diff = tc.paired_balanced_accuracy_diff(SYNTH, 0.45, 0.45, resamples=200)
    assert (diff.mean, diff.low, diff.high) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        tc.paired_balanced_accuracy_diff(SYNTH.iloc[0:0], 0.5, 0.45)
    with pytest.raises(ValueError):
        tc.select_threshold(SYNTH.iloc[0:0])


def test_selection_uses_only_dev_and_ties_go_to_production():
    dev = frame([("answerable", 0.9, 1, False, "dev"), ("unanswerable", 0.1, None, False, "dev")])
    assert tc.select_threshold(dev) == EVIDENCE_THRESHOLD  # every grid value is perfect: nearest to production
    separable = frame([("answerable", 0.62, 1, False, "dev")] * 3 + [("unanswerable", 0.58, None, False, "dev")] * 3)
    assert tc.select_threshold(separable, reference=0.45) == 0.60  # only 0.60 refuses 0.58 and answers 0.62


def test_decision_changes_only_outside_the_noise():
    # a large, clear held-out gain: the chosen threshold wins
    clear = frame([("answerable", 0.9, 1, False, "test")] * 20 + [("unanswerable", 0.5, None, False, "test")] * 20)
    final, diff, _ = tc.decide(clear, 0.60, 0.45)
    assert final == 0.60 and diff.low > 0
    # a one-question difference on a tiny set: keep production
    tiny = frame(
        [("answerable", 0.9, 1, False, "test")] * 10
        + [("unanswerable", 0.5, None, False, "test")]
        + [("unanswerable", 0.1, None, False, "test")] * 9
    )
    final, diff, reason = tc.decide(tiny, 0.60, 0.45)
    assert final == 0.45 and "keep" in reason


def test_loader_validates(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"items": [{"question": "x", "label": "answerable", "split": "dev"}]}))
    with pytest.raises(ValueError, match="expected_page"):
        tc.load_calibration_set(bad)
    bad.write_text(
        json.dumps({"items": [{"question": "x", "label": "unanswerable", "split": "val", "expected_page": None}]})
    )
    with pytest.raises(ValueError, match="split"):
        tc.load_calibration_set(bad)


def test_shipped_set_is_balanced_and_separate_from_other_sets():
    questions = tc.load_calibration_set()
    assert 60 <= len(questions) <= 80
    for split in tc.SPLITS:
        part = [q for q in questions if q.split == split]
        assert any(q.label == "unanswerable" for q in part) and any(q.label == "answerable" for q in part)
        assert abs(len(part) - len(questions) / 2) <= 1
    texts = [q.question.strip().lower() for q in questions]
    assert len(set(texts)) == len(texts)
    # not copied from the other eval files
    other = set()
    for name in ("holdout90.json",):
        from pathlib import Path

        for item in json.loads((Path(tc.DEFAULT_SET).parent / name).read_text()):
            other.add(item["question"].strip().lower())
    assert not set(texts) & other
