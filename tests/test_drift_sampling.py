import numpy as np
import pandas as pd

from src.monitoring.drift import sampling


def test_grouped_test_split_keeps_groups_disjoint():
    rows = []
    groups = []
    for g in range(50):
        label = "A" if g % 2 == 0 else "B"
        for _ in range(3):
            rows.append({"text": f"ticket group {g}", "label": label})
            groups.append(g)
    df = pd.DataFrame(rows)
    groups_arr = np.array(groups)

    test_df = sampling.grouped_test_split(df, groups_arr)
    assert len(test_df) > 0
    assert len(test_df) < len(df)

    # Every group in test_df must appear with all its 3 rows (no group split across train/test)
    counts = test_df["text"].value_counts()
    assert (counts == 3).all()


def test_test_split_delegates_to_grouped_when_groups_given():
    df = pd.DataFrame(
        {
            "text": [f"t{i}" for i in range(100)],
            "label": ["A" if i % 2 == 0 else "B" for i in range(100)],
        }
    )
    groups = np.array([i // 2 for i in range(100)])
    t1 = sampling.test_split(df, groups=groups)
    t2 = sampling.grouped_test_split(df, groups)
    assert t1.equals(t2)
