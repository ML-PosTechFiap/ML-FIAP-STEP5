"""Near-duplicate groups and leak-free splits for the triage dataset.

The tickets of this dataset are templated: many of them differ only in a few words, so a plain random split puts the
"same" ticket in train and test and the test score measures memorization. Here two tickets are in the same GROUP when
their sentence embeddings (the model the RAG uses) have cosine >= `threshold`, or when their cleaned text is
identical (same hash); groups are the connected components of that graph. A group never crosses train and test, and
never crosses two cross-validation folds (StratifiedGroupKFold).

Usage (sensitivity of the split to the threshold, written to docs/dataset.md):
    uv run python -m src.ml.training.dedup --sensitivity 0.80,0.85,0.90
"""

import argparse
import hashlib
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from src.config import SEED, TEST_SIZE

DEDUP_THRESHOLD = 0.85
EXTERNAL_MAX_SIMILARITY = 0.95  # an external ticket this close to a train ticket is not an independent sample
_BLOCK = 1000
MODELS_IN_SENSITIVITY = ("tfidf_logreg", "embedding_svc_rbf")


def text_hash(text: str) -> str:
    """sha256 of the text with case and whitespace normalized (the cleaned text already is)."""
    return hashlib.sha256(re.sub(r"\s+", " ", str(text)).strip().lower().encode("utf-8")).hexdigest()


def similarity_groups(vectors: np.ndarray, texts, threshold: float = DEDUP_THRESHOLD) -> np.ndarray:
    """Group id per row: components of (cosine >= threshold) OR (same text hash); L2-normalized vectors."""
    vectors = np.asarray(vectors, dtype=np.float32)
    n = len(vectors)
    rows, cols = [], []
    for start in range(0, n, _BLOCK):
        block = vectors[start : start + _BLOCK] @ vectors.T
        found_rows, found_cols = np.nonzero(block >= threshold)
        rows.append(found_rows + start)
        cols.append(found_cols)
    first_seen: dict[str, int] = {}
    for index, text in enumerate(texts):
        key = text_hash(text)
        if key in first_seen:
            rows.append(np.array([first_seen[key]]))
            cols.append(np.array([index]))
        else:
            first_seen[key] = index
    row, col = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def nearest_similarity(queries: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Cosine of each query to its nearest reference row (both L2-normalized)."""
    queries = np.asarray(queries, dtype=np.float32)
    references = np.asarray(references, dtype=np.float32)
    nearest = np.empty(len(queries))
    for start in range(0, len(queries), 512):
        nearest[start : start + 512] = (queries[start : start + 512] @ references.T).max(axis=1)
    return nearest


BIG_GROUP_SHARE = 0.03  # a group with more than 3% of all tickets always stays in train (see grouped_holdout)


def grouped_holdout(
    y, groups, test_size: float = TEST_SIZE, seed: int = SEED, big_group_share: float = BIG_GROUP_SHARE
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified holdout where no group is on both sides: the first fold of a shuffled StratifiedGroupKFold.

    Connected components chain, so a few groups are huge (at 0.85 the largest holds ~14% of the tickets). Left to the
    splitter, one of them can fill most of the test and the test would measure a single topic. Groups above
    `big_group_share` of the rows therefore always go to train; the rest is split so the test is `test_size` of ALL
    rows. The price: the test lacks the most templated clusters (documented in docs/dataset.md)."""
    y, groups = np.asarray(y), np.asarray(groups)
    sizes = np.bincount(groups)
    big = np.isin(groups, np.flatnonzero(sizes > big_group_share * len(groups)))
    rest = np.flatnonzero(~big)
    n_splits = max(2, round(1 / min(0.5, test_size * len(groups) / len(rest))))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test_in_rest = next(splitter.split(np.zeros(len(rest)), y[rest], groups[rest]))
    test = rest[test_in_rest]
    train = np.setdiff1d(np.arange(len(groups)), test)
    return train, test


def grouped_folds(y, groups, n_splits: int, seed: int = SEED):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def group_stats(groups: np.ndarray) -> dict:
    sizes = np.bincount(groups)
    return {
        "groups": int(len(sizes)),
        "singletons": int((sizes == 1).sum()),
        "largest_group": int(sizes.max()),
        "largest_share": round(float(sizes.max() / len(groups)), 4),
    }


def leakage_check(groups: np.ndarray, train_rows: np.ndarray, test_rows: np.ndarray) -> int:
    """Number of groups present on both sides of the split (must be 0)."""
    return len(set(groups[train_rows]) & set(groups[test_rows]))


def sensitivity(thresholds: list[float]) -> list[dict]:
    """Group structure and holdout composition for each threshold (no model is trained here)."""
    from sklearn.metrics import accuracy_score, f1_score

    from src.ml.preprocessing.dataset import load_processed
    from src.ml.training.embeddings import SentenceEmbedder
    from src.ml.training.pipelines import candidate_pipelines

    data = load_processed()
    vectors = SentenceEmbedder().transform(data["clean_text"])
    labels = data["label"].to_numpy()
    rows = []
    for threshold in thresholds:
        groups = similarity_groups(vectors, data["clean_text"], threshold)
        train, test = grouped_holdout(labels, groups)
        scores = {}
        for name, pipeline in candidate_pipelines(SEED).items():
            if name in MODELS_IN_SENSITIVITY:  # raw (uncalibrated) fit on the train rows, measured on the test rows
                frame = data[["clean_text"]]
                pipeline.fit(frame.iloc[train], labels[train])
                predicted = pipeline.predict(frame.iloc[test])
                scores[name] = {
                    "f1_macro": round(float(f1_score(labels[test], predicted, average="macro")), 4),
                    "accuracy": round(float(accuracy_score(labels[test], predicted)), 4),
                }
        rows.append(
            {
                "threshold": threshold,
                **group_stats(groups),
                "test_rows": int(len(test)),
                "test_share": round(len(test) / len(labels), 4),
                "groups_crossing": leakage_check(groups, train, test),
                "models": scores,
                "max_similarity_test_to_train": round(
                    float(nearest_similarity(vectors[test], vectors[train]).max()), 4
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sensitivity", default="0.80,0.85,0.90")
    for row in sensitivity([float(item) for item in parser.parse_args().sensitivity.split(",")]):
        print(row)


if __name__ == "__main__":
    main()
