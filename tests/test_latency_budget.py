"""Latency budget per /chat stage: deterministic fake clock, offline, no real time."""

from __future__ import annotations

import pytest

from src.rag import latency_budget as lb

QUESTIONS = [
    "How do I reset the router to factory settings?",
    "What is the Wi-Fi password printed on the label?",
    "How do I update the firmware?",
    "What is the capital of France?",
    "How do I install the app on my phone?",
    "Where is the WPS button?",
]


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    return lb.measure(QUESTIONS, tmp_path_factory.mktemp("latency"))


def test_every_stage_is_within_budget(measured) -> None:
    assert lb.check(measured, lb.load_budget()) == []
    assert set(measured.stages) <= set(lb.load_budget())


def test_two_runs_are_identical(measured, tmp_path_factory) -> None:
    again = lb.measure(QUESTIONS, tmp_path_factory.mktemp("latency2"))
    assert again == measured


def test_slow_stage_fails_naming_it(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(lb, "EMBED_QUERY_COST", 0.05)
    slow = lb.measure(QUESTIONS[:3], tmp_path)
    problems = lb.check(slow, lb.load_budget())
    assert any("'retrieval'" in p and "p50" in p for p in problems)
    assert not any("'triage'" in p for p in problems)


def test_new_stage_without_budget_fails() -> None:
    measurement = lb.Measurement({"rerank": {"p50": 1.0, "p95": 1.0, "n": 1}}, 1)
    problems = lb.check(measurement, lb.load_budget())
    assert problems == ["etapa 'rerank' sem orçamento em data/eval/latency_budget.json"]


def test_budget_file_covers_the_service_stages() -> None:
    assert set(lb.load_budget()) == set(lb.STAGES)


def test_percentile_nearest_rank() -> None:
    assert lb.percentile([1, 2, 3, 4], 50) == 2
    assert lb.percentile([1, 2, 3, 4], 95) == 4
    assert lb.percentile([5], 95) == 5
