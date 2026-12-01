"""Access to the model loaded once at startup (stored in app.state by the lifespan in api/main.py)."""

from fastapi import HTTPException, Request, status

from src.ml.prediction.predictor import TriagePredictor


def get_predictor(request: Request) -> TriagePredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modelo de triagem não carregado.")
    return predictor
