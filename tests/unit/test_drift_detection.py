"""Drift detection with Evidently on synthetic tickets: degraded data is flagged, untouched data is not.

No network and no downloaded dataset: a tiny TF-IDF model is fitted here on generated tickets.
"""

import warnings

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.ml.preprocessing.text import clean_text
from src.ml.training.pipelines import TEXT_COLUMN, make_pipeline
from src.monitoring.drift.degradation import DegradationConfig, degrade
from src.monitoring.drift.features import MONITORED_COLUMNS, build_monitoring_frame, text_descriptors, tfidf_vocabulary
from src.monitoring.drift.sampling import disjoint_samples
from src.monitoring.reports.evidently_report import run_report
from tests.unit.test_drift_degradation import make_tickets

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def world():
    warnings.simplefilter("ignore")
    data = make_tickets(2400, seed=5)
    data["clean_text"] = data["text"].map(clean_text)
    train, rest = data.iloc[:900], data.iloc[900:]
    pipeline = make_pipeline(LogisticRegression(max_iter=300)).fit(train[[TEXT_COLUMN]], train["label"])
    reference_raw, control_raw, current_raw = disjoint_samples(rest.reset_index(drop=True), size=400, seed=1)
    german = pd.DataFrame(
        {
            "text": ["Mein Router funktioniert nicht mehr seit dem Firmware Update bitte helfen"] * 30,
            "label": ["Technical"] * 30,
        }
    )
    degraded_raw, _ = degrade(current_raw, german, seed=1, config=DegradationConfig(surge_label="Outage"))
    return {
        "reference": build_monitoring_frame(reference_raw, pipeline),
        "control": build_monitoring_frame(control_raw, pipeline),
        "degraded": build_monitoring_frame(degraded_raw, pipeline),
        "pipeline": pipeline,
    }


def test_monitored_frame_has_the_expected_columns(world):
    frame = world["reference"]
    assert list(frame.columns) == MONITORED_COLUMNS
    assert frame["confidence"].between(0, 1).all()
    assert frame["oov_ratio"].between(0, 1).all()


def test_oov_ratio_counts_words_the_model_does_not_know(world):
    vocabulary = tfidf_vocabulary(world["pipeline"])
    known = text_descriptors("router firmware error", "router firmware error", vocabulary)
    unknown = text_descriptors("zzzz qqqq xxxx", "zzzz qqqq xxxx", vocabulary)
    assert known["oov_ratio"] == 0.0
    assert unknown["oov_ratio"] == 1.0


def test_degraded_data_is_flagged_and_saved_as_html(world, tmp_path):
    html = tmp_path / "drift.html"
    summary = run_report(world["reference"], world["degraded"], "degradado", html)
    assert summary.dataset_drift
    assert summary.drift_share >= 0.5
    assert {"oov_ratio", "char_count", "predicted_category", "label"} <= set(summary.drifted_columns)
    assert html.exists() and html.stat().st_size > 10_000
    assert summary.current_scores.accuracy < summary.reference_scores.accuracy


def test_untouched_data_is_not_flagged(world):
    summary = run_report(world["reference"], world["control"], "controle")
    assert not summary.dataset_drift
    assert summary.drifted_count == 0
    assert summary.drifted_columns == []


def test_summary_is_serialisable(world):
    summary = run_report(world["reference"], world["control"], "controle")
    data = summary.to_dict()
    assert data["drifted_columns"] == []
    assert len(data["columns"]) == 9
