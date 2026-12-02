"""POST /chat: triage first, then RAG over the PDF manuals, with guardrails before and after the LLM.

HTTP status (documented in the README):
- 200: answered, not found in the manual, routed to a non-technical queue, out of the manual's scope, or answer
  withheld by an output guardrail — the request was valid; `status` and `guardrails` say what happened.
- 400: the question was blocked by an input guardrail (prompt injection or banned topic): a policy violation by
  the client. The body has the same structure, with guardrails.blocked = true and the reason code.
- 422: invalid input (empty, blank or over 1000 characters).
- 429: more than CHAT_RATE_LIMIT_PER_MINUTE requests from the same IP in 60 s (Retry-After in seconds).
- 503: RAG not available (no manual/index) or no LLM configured (no API key) for a technical question.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from api.dependencies.chat import get_chat_service
from api.dependencies.model import get_predictor
from api.dependencies.rate_limit import limit_chat_requests
from api.schemas.chat import ChatRequest, ChatResponse, GuardrailsOut, RoutingOut, SourceOut
from src.ml.prediction.predictor import TriagePredictor
from src.rag.generation.llm import LLMUnavailableError
from src.rag.service import ChatOutcome, SupportChatService

router = APIRouter(tags=["chat"])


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
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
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
    predictor: Annotated[TriagePredictor, Depends(get_predictor)],
    service: Annotated[SupportChatService, Depends(get_chat_service)],
):
    try:
        outcome = service.answer(request.question, predictor)
    except LLMUnavailableError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
    body = _response(outcome)
    if outcome.blocked and outcome.status == "blocked" and outcome.reason and outcome.reason.value.startswith("INPUT"):
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=body.model_dump())
    return body
