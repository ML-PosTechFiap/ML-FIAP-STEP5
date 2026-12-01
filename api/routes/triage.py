from typing import Annotated

from fastapi import APIRouter, Depends

from api.dependencies.model import get_predictor
from api.schemas.triage import CategoryScore, TicketRequest, TriageResponse
from src.guardrails.pii import mask_pii
from src.ml.prediction.predictor import TriagePredictor

router = APIRouter(tags=["triage"])


@router.post(
    "/triage",
    response_model=TriageResponse,
    summary="Classifica a categoria (fila) de um chamado de suporte",
    responses={422: {"description": "Texto vazio, só espaços ou com mais de 1000 caracteres."}},
)
def triage(ticket: TicketRequest, predictor: Annotated[TriagePredictor, Depends(get_predictor)]) -> TriageResponse:
    prediction = predictor.predict(mask_pii(ticket.text).text)
    return TriageResponse(
        category=prediction.category,
        confidence=round(prediction.confidence, 4),
        alternatives=[CategoryScore(category=c, probability=round(p, 4)) for c, p in prediction.alternatives],
        model_name=predictor.metadata.get("model_name", "unknown"),
        model_version=predictor.metadata.get("registered_version"),
    )
