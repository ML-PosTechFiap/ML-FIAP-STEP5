"""Checks on the REAL dataset and the REAL embedding model (marker `heavy`: `pytest -m heavy`, 1-2 minutes).
They skip, instead of failing, when the processed dataset or the cached embedding model is not on this machine."""

import numpy as np
import pytest

from src.config import SEED
from src.ml.evaluation.external import EXTERNAL_PATH, load_external, overlap_with_train
from src.ml.training.dedup import (
    DEDUP_THRESHOLD,
    grouped_holdout,
    leakage_check,
    nearest_similarity,
    similarity_groups,
)

pytestmark = pytest.mark.heavy


@pytest.fixture(scope="module")
def corpus():
    try:
        from src.ml.preprocessing.dataset import load_processed
        from src.ml.training.embeddings import SentenceEmbedder

        data = load_processed()
        vectors = SentenceEmbedder().transform(data["clean_text"])
    except Exception as error:  # no dataset or no cached model: nothing to check here
        pytest.skip(f"dataset or embedding model not available offline: {error}")
    groups = similarity_groups(vectors, data["clean_text"], DEDUP_THRESHOLD)
    return data, vectors, groups


def test_real_split_has_no_leak_and_is_deterministic(corpus):
    data, vectors, groups = corpus
    labels = data["label"].to_numpy()
    train, test = grouped_holdout(labels, groups)
    assert leakage_check(groups, train, test) == 0
    assert nearest_similarity(vectors[test], vectors[train]).max() < DEDUP_THRESHOLD
    assert 0.10 < len(test) / len(labels) < 0.30
    again = similarity_groups(vectors, data["clean_text"], DEDUP_THRESHOLD)
    assert np.array_equal(groups, again)
    assert np.array_equal(grouped_holdout(labels, again, seed=SEED)[1], test)  # rerun: difference 0.0


def test_external_set_does_not_intersect_the_training_data(corpus):
    data, vectors, groups = corpus
    external = load_external(EXTERNAL_PATH, sorted(data["label"].unique()))
    if external is None or not external["texts"]:
        pytest.skip("data/eval/triage_external.json not written yet")
    from src.ml.training.embeddings import SentenceEmbedder

    overlap = overlap_with_train(
        external["texts"],
        SentenceEmbedder().transform(external["texts"]),
        data["clean_text"],  # all 11.9k tickets, stricter than only the train split
        vectors,
    )
    assert overlap["same_hash"] == 0, "external tickets that are in the training data (same hash)"
    assert overlap["too_similar"] == 0, (
        f"external tickets with cosine >= 0.95 to train (max {overlap['max_similarity']})"
    )
