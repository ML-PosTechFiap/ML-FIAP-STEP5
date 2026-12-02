import logging

import pytest

from src.config import evidence_threshold


def test_default_is_the_evidence_threshold_045():
    assert evidence_threshold({}) == 0.45


def test_new_variable_sets_the_threshold():
    assert evidence_threshold({"RAG_EVIDENCE_THRESHOLD": "0.5"}) == 0.5


def test_old_variable_is_ignored_with_a_warning(caplog):
    # its value (a chunk cosine, default 0.30) must not become an evidence threshold by accident
    with caplog.at_level(logging.WARNING, logger="support_copilot.config"):
        value = evidence_threshold({"RAG_RELEVANCE_THRESHOLD": "0.30"})
    assert value == 0.45
    assert "RAG_RELEVANCE_THRESHOLD is deprecated and ignored" in caplog.text
    assert "RAG_EVIDENCE_THRESHOLD" in caplog.text


def test_both_variables_use_only_the_new_one_and_still_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="support_copilot.config"):
        value = evidence_threshold({"RAG_RELEVANCE_THRESHOLD": "0.3", "RAG_EVIDENCE_THRESHOLD": "0.55"})
    assert value == 0.55 and "deprecated" in caplog.text


def test_a_clean_environment_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="support_copilot.config"):
        evidence_threshold({"RAG_EVIDENCE_THRESHOLD": "0.45"})
    assert caplog.text == ""


def test_invalid_value_fails_loudly():
    with pytest.raises(ValueError):
        evidence_threshold({"RAG_EVIDENCE_THRESHOLD": "high"})
