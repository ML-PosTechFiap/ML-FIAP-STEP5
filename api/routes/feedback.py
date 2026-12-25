import logging

from fastapi import APIRouter, Depends, Request

from api.dependencies.rate_limit import limit_chat_requests
from api.schemas.feedback import FeedbackRequest, FeedbackResponse
from src.observability.interactions import build_feedback_record

logger = logging.getLogger("support_copilot.api")

router = APIRouter(tags=["chat"])


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Voto (👍/👎) em uma resposta do /chat",
    dependencies=[Depends(limit_chat_requests)],
)
def feedback(payload: FeedbackRequest, http: Request) -> FeedbackResponse:
    """Counts one vote per `request_id` (idempotent). It stores the vote, the reason code, the intent and the scores of
    that answer, never the question or any text. Same rate limit as /chat. An unknown id is ignored, not an error."""
    metrics = http.app.state.metrics
    result, entry = metrics.recent.claim(payload.request_id, payload.vote, payload.reason)
    if result == "recorded" and entry is not None:
        metrics.feedback.labels(payload.vote).inc()
        interaction_log = http.app.state.interaction_log
        if interaction_log is not None:
            interaction_log.append(build_feedback_record(payload.request_id, payload.vote, payload.reason, entry))
    return FeedbackResponse(status=result)
