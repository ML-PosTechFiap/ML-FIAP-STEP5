"""The follow-up evaluation set and its metrics (no model, no network)."""

import json

import pandas as pd
import pytest

from src.rag.evaluation import (
    FOLLOWUP_FILE,
    evaluate_followups,
    followup_metrics,
    followup_rewriter,
    load_followup_file,
    parse_followup_splits,
    run_followups,
)


@pytest.fixture(scope="module")
def cases():
    return load_followup_file()


def test_set_is_large_enough_and_half_is_holdout(cases):
    first = [case for case in cases if case.split in ("dev", "holdout")]
    holdout = [case for case in first if case.split == "holdout"]
    assert len(first) >= 40
    assert abs(len(holdout) - len(first) / 2) <= 2
    assert len([case for case in cases if case.split == "holdout_v2"]) >= 20


def test_every_kind_is_present_in_both_splits(cases):
    for split in ("dev", "holdout", "holdout_v2"):
        kinds = {case.kind for case in cases if case.split == split}
        assert kinds == {"rewrite", "standalone", "out_of_scope", "near_domain", "ambiguous"}


def test_history_respects_the_api_limits(cases):
    for case in cases:
        assert len(case.history) <= 3
        assert sum(len(turn["question"]) + len(turn["answer"]) for turn in case.history) <= 2000


def test_rewrite_cases_have_an_oracle_and_standalone_ones_do_not(cases):
    for case in cases:
        assert bool(case.oracle_question) == (case.kind == "rewrite")
        assert (case.expect == "answer") == bool(case.expected_terms)


def test_no_question_appears_twice_with_the_same_history(cases):
    keys = [(case.question, tuple(turn["question"] for turn in case.history)) for case in cases]
    assert len(keys) == len(set(keys))


def test_loader_rejects_bad_items(tmp_path):
    base = {"id": "x", "kind": "rewrite", "split": "dev", "question": "q", "expect": "answer", "expected_terms": ["a"]}
    for patch in ({"split": "test"}, {"kind": "other"}, {"oracle_question": None}, {"history": [{}]}):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps([{**base, **patch}]), encoding="utf-8")
        with pytest.raises(ValueError):
            load_followup_file(path)
    assert FOLLOWUP_FILE.exists()


class StubService:
    """Answers with a canned text per question; counts the calls."""

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def answer(self, question, predictor):
        from src.rag.service import ChatOutcome, Source

        self.asked.append(question)
        text = self.answers.get(question)
        if text is None:
            return ChatOutcome(status="not_found", answer="Não encontrei")
        return ChatOutcome(status="answered", answer=text, sources=[Source("m", 10, "x", 0.5)])


def test_none_rewriter_sends_the_raw_question_and_oracle_sends_the_full_one(cases):
    rewrite_case = next(case for case in cases if case.kind == "rewrite")
    assert followup_rewriter("none")(rewrite_case) == (rewrite_case.question, "standalone")
    assert followup_rewriter("oracle")(rewrite_case) == (rewrite_case.oracle_question, "rewritten")
    other = next(case for case in cases if case.kind == "standalone")
    assert followup_rewriter("oracle")(other) == (other.question, "standalone")


def test_metrics_count_hits_refusals_and_wrong_evidence(cases):
    rewrite_case = next(case for case in cases if case.kind == "rewrite" and case.split == "dev")
    refuse_case = next(case for case in cases if case.kind == "out_of_scope" and case.split == "dev")
    subset = [rewrite_case, refuse_case]
    service = StubService(
        {rewrite_case.oracle_question: " ".join(rewrite_case.expected_terms), refuse_case.question: "x"}
    )
    frame = evaluate_followups(service, subset, "oracle")
    row = followup_metrics(frame).set_index("split").loc["dev"]
    assert row["answer_hit"] == 1.0 and row["wrong_evidence"] == 1.0 and row["wrong_evidence_out_of_scope"] == 1.0
    assert row["refusal_rate"] == 0.0 and row["false_refusal"] == 0.0


def test_ambiguous_resolution_is_a_refusal_that_never_reaches_the_pipeline(cases, monkeypatch):
    import src.rag.evaluation as evaluation

    monkeypatch.setattr(evaluation, "followup_rewriter", lambda name: lambda case: (case.question, "ambiguous"))
    service = StubService({})
    frame = evaluate_followups(service, [cases[0]], "followup")
    assert service.asked == [] and frame.loc[0, "status"] == "refused_ambiguous" and not frame.loc[0, "answered"]


def test_empty_groups_give_none_not_zero():
    frame = pd.DataFrame(
        [
            {
                "split": "dev",
                "kind": "rewrite",
                "expect": "answer",
                "answered": True,
                "answer_hit": True,
                "resolution": "standalone",
            }
        ]
    )
    row = followup_metrics(frame).set_index("split").loc["dev"]
    assert row["wrong_evidence"] is None or pd.isna(row["wrong_evidence"])


def test_splits_are_validated():
    assert parse_followup_splits("dev, holdout_v2") == ("dev", "holdout_v2")
    for bad in ("", "devv", "dev,holdout2", " , "):
        with pytest.raises(ValueError):
            parse_followup_splits(bad)
    with pytest.raises(ValueError):
        run_followups(splits=("nope",))


def test_cli_exits_with_an_error_on_an_invalid_split(monkeypatch, capsys):
    import sys

    from src.rag.evaluation import main

    monkeypatch.setattr(sys, "argv", ["evaluation", "--followup", "--splits", "devv"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2 and "invalid split" in capsys.readouterr().err
