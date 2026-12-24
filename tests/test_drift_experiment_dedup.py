import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.monitoring.drift.degradation import DegradationConfig
from src.monitoring.drift.experiment import result_to_json, run_experiment


def test_run_experiment_with_groups_uses_grouped_split(tmp_path, toy_model_path):
    rows = []
    groups = []
    for g in range(60):
        label = "A" if g % 2 == 0 else "B"
        for _ in range(3):
            rows.append({"text": f"ticket group {g}", "clean_text": f"ticket group {g}", "label": label})
            groups.append(g)
    df = pd.DataFrame(rows)
    groups_arr = np.array(groups)

    dummy_summary = MagicMock()
    dummy_summary.to_dict.return_value = {"drifted_columns": [], "drifted_count": 0, "dataset_drift": False}
    with patch("src.monitoring.drift.experiment.run_report", return_value=dummy_summary):
        res = run_experiment(
            out_dir=tmp_path,
            sample_size=6,
            config=DegradationConfig(surge_label="A"),
            model_path=toy_model_path,
            data=df,
            foreign_pool=df.copy(),
            single_steps=False,
            groups=groups_arr,
        )

    assert res.split_mode == "grouped"
    payload = json.loads(result_to_json(res))
    assert payload["split_mode"] == "grouped"
