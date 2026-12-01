import pytest

from src.ml.prediction.predictor import TriagePredictor


def test_predictor_returns_category_confidence_and_alternatives(toy_model_path):
    predictor = TriagePredictor.load(toy_model_path)
    prediction = predictor.predict("I was billed twice, please refund the charge", top_k=3)
    assert prediction.category == "Billing and Payments"
    assert 0 < prediction.confidence <= 1
    assert len(prediction.alternatives) == 2
    assert prediction.confidence >= max(probability for _, probability in prediction.alternatives)
    assert predictor.metadata["model_name"] == "toy_logreg"


def test_missing_model_has_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Treine antes"):
        TriagePredictor.load(tmp_path / "missing.joblib")
