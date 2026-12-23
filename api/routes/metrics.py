from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["observability"])


@router.get(
    "/metrics",
    summary="Métricas no formato Prometheus (sem dados pessoais)",
    include_in_schema=False,
    response_class=Response,
)
def metrics(request: Request) -> Response:
    """Counters and histograms of /chat plus the readiness gauges. Only numbers and fixed labels: no question text.
    Expose it on the internal network only (it is not behind the rate limit)."""
    state = request.app.state
    collected = state.metrics
    chat = getattr(state, "chat_service", None)
    collected.model_loaded.set(1 if getattr(state, "predictor", None) else 0)
    collected.rag_ready.set(1 if chat else 0)
    collected.llm_configured.set(1 if chat and chat.llm_available else 0)
    collected.manual_chunks.set(chat.index.chunk_count if chat else 0)
    return Response(generate_latest(collected.registry), media_type=CONTENT_TYPE_LATEST)
