"""Reference / control / current samples, all taken from the held-out test split.

The model was fitted on the training split, so on training data it is over-confident (and more accurate) than on
anything new: comparing training rows with fresh rows would show "drift" even with no change at all. The test
split was never seen by the model, so reference, control and current are comparable and drawn without overlap.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED, TEST_SIZE
from src.ml.training.dedup import grouped_holdout


def grouped_test_split(data: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Group-deduplicated test split (no near-duplicate group crosses train/test)."""
    _, test_idx = grouped_holdout(data["label"].to_numpy(), np.asarray(groups), test_size=TEST_SIZE, seed=SEED)
    return data.iloc[test_idx].reset_index(drop=True)


def test_split(data: pd.DataFrame, groups: np.ndarray | None = None) -> pd.DataFrame:
    """Returns the held-out test split; uses grouped_test_split when `groups` is provided."""
    if groups is not None:
        return grouped_test_split(data, groups)
    _, test = train_test_split(data, test_size=TEST_SIZE, stratify=data["label"], random_state=SEED)
    return test.reset_index(drop=True)


def disjoint_samples(frame: pd.DataFrame, size: int, seed: int, parts: int = 3) -> list[pd.DataFrame]:
    """Cuts `parts` non-overlapping samples of `size` rows, each with the class mix of the whole frame.

    Stratified on purpose: reference and control stand for "normal traffic", and a random cut of a 10-class
    problem can differ in its class mix by chance alone, which a chi-square test would flag (a false alarm that
    says nothing about the data). The degraded sample is stratified too, before the degradations break it.
    """
    if size * parts > len(frame):
        raise ValueError(f"Amostras de {size} x {parts} não cabem em {len(frame)} linhas.")
    shuffled = frame.sample(frac=1.0, random_state=seed)
    # Deal each class's rows round-robin to the parts, so every part gets (almost) the same proportions.
    position = shuffled.groupby("label").cumcount() + shuffled.groupby("label").ngroup()
    groups = [shuffled[(position % parts) == i] for i in range(parts)]
    return [_stratified_head(group, size, seed + i) for i, group in enumerate(groups)]


def _stratified_head(group: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """About `size` rows of `group`, taking the same fraction of each class (keeps the class mix)."""
    fraction = min(1.0, size / len(group))
    picked = group.groupby("label", group_keys=False).sample(frac=fraction, random_state=seed)
    return picked.sample(frac=1.0, random_state=seed).reset_index(drop=True)
