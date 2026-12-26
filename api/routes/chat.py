"""POST /chat: triage first, then RAG over the PDF manuals, with guardrails before and after the LLM.

HTTP status (documented in the README):
- 200: answered, not found in the manual, routed to a non-technical queue, out of the manual's scope, or answer
  withheld by an output guardrail — the request was valid; `status` and `guardrails` say what happened.
- 400: the question was blocked by an input guardrail (prompt injection or banned topic): a policy violation by
  the client. The body has the same structure, with guardrails.blocked = true and the reason code.
- 422: invalid input (empty, blank or over 1000 characters; `history` with more than 3 turns or a text over 2000
  characters).
- 429: more than CHAT_RATE_LIMIT_PER_MINUTE requests from the same IP in 60 s (Retry-After in seconds).
- 503: RAG not available (no manual/index) or no LLM configured (no API key) for a technical question.
"""

import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from api.dependencies.chat import get_chat_service
from api.dependencies.model import get_predictor
from api.dependencies.rate_limit import limit_chat_requests
from api.schemas.chat import ChatRequest, ChatResponse, GuardrailsOut, RoutingOut, SourceOut
from src.ml.prediction.predictor import TriagePredictor
from src.observability.guardrails import injection_log_fields
from src.observability.interactions import build_record
from src.rag.generation.llm import LLMUnavailableError
from src.rag.service import ChatOutcome, SupportChatService

router = APIRouter(tags=["chat"])
logger = logging.getLogger("support_copilot.chat")


def _routing(outcome: ChatOutcome) -> RoutingOut | None:
    if outcome.routing is None:
        return None
    decision = outcome.routing
    return RoutingOut(to_rag=decision.to_rag, reason=decision.reason, best_score=decision.best_score)


def _response(outcome: ChatOutcome) -> ChatResponse:
    return ChatResponse(
        status=outcome.status,
        answer=outcome.answer,
        category=outcome.category,
        confidence=outcome.confidence,
        sources=[SourceOut(**vars(source)) for source in outcome.sources],
        routing=_routing(outcome),
        guardrails=GuardrailsOut(
            blocked=outcome.blocked,
            reason=outcome.reason.value if outcome.reason else None,
            pii_masked=outcome.pii_masked,
            flags=outcome.flags,
        ),
        **({"resolved_question": outcome.resolved_question} if outcome.resolved_question is not None else {}),
    )


def _observe(http: Request, question: str, outcome: ChatOutcome, elapsed: float, llm: str) -> None:
    """Metrics, one structured log line and the anonymous interaction record. Never raises: observing must not break
    /chat. Only numbers and codes are used; the question only goes through question_shape."""
    try:
        http.app.state.metrics.observe_outcome(outcome, elapsed)
        record = build_record(http.state.request_id, question, outcome, elapsed, llm)
        logger.info(
            "chat_request",
            extra={
                "fields": {
                    **injection_log_fields(outcome),
                    **{
                        key: record[key]
                        for key in (
                            "status",
                            "reason",
                            "category",
                            "chunks",
                            "evidence_score",
                            "pii_count",
                            "total_ms",
                            "stage_ms",
                        )
                    },
                }
            },
        )
        interaction_log = http.app.state.interaction_log
        if interaction_log is not None:
            interaction_log.append(record)
    except Exception as error:  # noqa: BLE001 - observability is best effort
        logger.warning("observability failed: %s", type(error).__name__)


@router.post(
    "/chat",
    response_model=ChatResponse,
    response_model_exclude_unset=True,  # without `history` the body has no `resolved_question`: same as before
    summary="Responde dúvidas técnicas com base no manual em PDF (RAG + guardrails)",
    dependencies=[Depends(limit_chat_requests)],
    responses={
        400: {"model": ChatResponse, "description": "Bloqueado por guardrail de entrada (injection/tema proibido)."},
        422: {"description": "Pergunta vazia, só espaços ou com mais de 1000 caracteres."},
        429: {"description": "Limite de requisições por minuto excedido; veja o cabeçalho Retry-After."},
        503: {"description": "RAG ou LLM indisponível (ex.: sem GOOGLE_API_KEY)."},
    },
)
def chat(
    request: ChatRequest,
    http: Request,
    predictor: Annotated[TriagePredictor, Depends(get_predictor)],
    service: Annotated[SupportChatService, Depends(get_chat_service)],
):
    metrics = http.app.state.metrics
    started = time.perf_counter()
    try:
        outcome = service.answer(request.question, predictor, request.history)
    except LLMUnavailableError as error:
        metrics.observe_failure("unavailable", time.perf_counter() - started)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
    except Exception:
        metrics.observe_failure("error", time.perf_counter() - started)
        raise
    elapsed = time.perf_counter() - started
    _observe(http, request.question, outcome, elapsed, service.llm_name)
    body = _response(outcome)
    if outcome.blocked and outcome.status == "blocked" and outcome.reason and outcome.reason.value.startswith("INPUT"):
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=body.model_dump(exclude_unset=True))
    return body
