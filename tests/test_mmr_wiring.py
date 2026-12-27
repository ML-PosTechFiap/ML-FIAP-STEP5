"""MMR wired into ManualIndex: off by default, configurable, and measured offline."""

from __future__ import annotations

import pytest

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.rag.evaluation import EVAL_QUESTIONS
from src.rag.mmr_eval import evaluate_mmr
from src.rag.retrieval.vectorstore import ManualIndex
from tests.fakes import BagOfWordsEmbeddings


def _index(manual_dir, **kwargs) -> ManualIndex:
    return ManualIndex.from_folder(manual_dir, BagOfWordsEmbeddings(), CHUNK_SIZE, CHUNK_OVERLAP, **kwargs)


def test_default_is_off_and_lambda_one_matches_it(manual_dir) -> None:
    off, one = _index(manual_dir, mmr_lambda=None), _index(manual_dir, mmr_lambda=1.0)
    for question, _ in EVAL_QUESTIONS[:20]:
        assert [h.document.metadata["chunk_id"] for h in off.search(question, 4)] == [
            h.document.metadata["chunk_id"] for h in one.search(question, 4)
        ]


def test_mmr_keeps_best_chunk_first_and_returns_k(manual_dir) -> None:
    off, mmr = _index(manual_dir, mmr_lambda=None), _index(manual_dir, mmr_lambda=0.5, mmr_fetch_k=8)
    question = EVAL_QUESTIONS[0][0]
    base, diverse = off.search(question, 4), mmr.search(question, 4)
    assert len(diverse) == 4
    assert diverse[0].document.metadata["chunk_id"] == base[0].document.metadata["chunk_id"]


def test_invalid_parameters_rejected(manual_dir) -> None:
    with pytest.raises(ValueError):
        _index(manual_dir, mmr_lambda=1.5)
    with pytest.raises(ValueError):
        _index(manual_dir, mmr_lambda=0.5, mmr_fetch_k=0)


def test_offline_evaluation_does_not_lose_relevance_and_reduces_redundancy(manual_dir) -> None:
    index = _index(manual_dir)
    before = evaluate_mmr(index, 1.0)
    after = evaluate_mmr(index, 0.7)
    assert after["hit@4"] >= before["hit@4"]
    assert after["mrr"] >= before["mrr"]
    assert after["redundancy"] < before["redundancy"]
