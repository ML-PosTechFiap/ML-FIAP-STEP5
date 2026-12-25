"""FastAPI application of the Support Copilot. Run: uv run uvicorn api.main:app --reload  (Swagger at /docs)."""

import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.dependencies.rate_limit import SlidingWindowRateLimiter
from api.middleware.request_context import RequestContextMiddleware
from api.routes import ROUTERS
from src.config import (
    CHAT_RATE_LIMIT_PER_MINUTE,
    CHAT_RATE_LIMIT_TRUSTED_PROXY_HOPS,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    EVIDENCE_THRESHOLD,
    MANUALS_DIR,
    MODEL_PATH,
    TECHNICAL_QUEUES,
    TOP_K,
    VECTORSTORE_DIR,
)
from src.ml.prediction.predictor import TriagePredictor
from src.observability.feedback import PersistentInteractions
from src.observability.interactions import InteractionLog, interaction_log_from_env
from src.observability.logging import configure_logging
from src.observability.metrics import ChatMetrics
from src.rag.generation.llm import describe, llm_from_env
from src.rag.service import SupportChatService

logger = logging.getLogger("support_copilot.api")


def default_chat_service() -> SupportChatService:
    """Builds the RAG from config: local embeddings, FAISS index of manuals/ (cached in models/vectorstore), LLM."""
    from src.rag.retrieval.vectorstore import ManualIndex, local_embeddings

    embeddings = local_embeddings(EMBEDDING_MODEL)
    index = ManualIndex.from_folder(
        MANUALS_DIR,
        embeddings,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        cache_dir=VECTORSTORE_DIR,
        model_name=EMBEDDING_MODEL,
    )
    return SupportChatService(
        index=index,
        llm=llm_from_env(embeddings=embeddings),
        technical_queues=TECHNICAL_QUEUES,
        top_k=TOP_K,
        relevance_threshold=EVIDENCE_THRESHOLD,
        llm_name=describe(),
    )


def create_app(
    model_path: Path = MODEL_PATH,
    chat_service_factory: Callable[[], SupportChatService | None] | None = default_chat_service,
    chat_rate_limit_per_minute: int = CHAT_RATE_LIMIT_PER_MINUTE,
    trusted_proxy_hops: int = CHAT_RATE_LIMIT_TRUSTED_PROXY_HOPS,
    clock: Callable[[], float] = time.monotonic,
    interaction_log: InteractionLog | None = None,
    metrics_token: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Loaded once per process; requests share them. Without a model or a RAG the API stays up and says so.
        try:
            app.state.predictor = TriagePredictor.load(model_path)
            logger.info("Modelo carregado: %s", app.state.predictor.metadata.get("model_name"))
        except FileNotFoundError as error:
            app.state.predictor = None
            logger.warning("%s", error)
        app.state.chat_service, app.state.chat_error = None, "RAG desativado."
        if chat_service_factory is not None:
            try:
                app.state.chat_service = chat_service_factory()
                if app.state.chat_service and not app.state.chat_service.llm_available:
                    logger.warning("RAG pronto, mas sem LLM: defina GOOGLE_API_KEY (ou OPENAI_API_KEY).")
            except (FileNotFoundError, ValueError) as error:
                app.state.chat_error = str(error)
                logger.warning("RAG indisponível: %s", error)
        yield

    app = FastAPI(
        title="Copilot de Suporte",
        version="0.1.0",
        description=(
            "Triagem de chamados (modelo clássico rastreado no MLflow) e /chat com RAG sobre manuais em PDF, "
            "com guardrails de entrada, privacidade (LGPD), relevância e saída."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        # Same 422 body as FastAPI, minus the echoed "input": a ticket can carry personal data (LGPD), and it
        # should not come back in error responses or end up in client/proxy logs.
        details = [
            {key: value for key, value in item.items() if key not in {"input", "ctx", "url"}} for item in error.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": jsonable_encoder(details)}
        )

    # Observability: own metrics registry per app; the anonymous interaction log is off unless INTERACTION_LOG_PATH is
    # set (or a log is passed in). JSON logs with the request id go to stderr.
    configure_logging()
    app.state.metrics = ChatMetrics()
    app.state.metrics.recent = PersistentInteractions(os.getenv("FEEDBACK_DB_PATH", "data/feedback.sqlite3"))
    app.state.interaction_log = interaction_log if interaction_log is not None else interaction_log_from_env()
    app.state.chat_rate_limiter = SlidingWindowRateLimiter(chat_rate_limit_per_minute, clock=clock)
    app.state.trusted_proxy_hops = trusted_proxy_hops
    # Production refuses startup without a metrics credential; development remains compatible.
    app.state.metrics_token = (metrics_token if metrics_token is not None else os.getenv("METRICS_TOKEN", "")).strip()
    app_env = os.getenv("APP_ENV", "").strip().lower()
    app.state.metrics_allow_anonymous = app_env == "development"
    if app_env == "production" and not app.state.metrics_token:
        raise ValueError("METRICS_TOKEN is required when APP_ENV=production")
    app.add_middleware(RequestContextMiddleware)
    for router in ROUTERS:
        app.include_router(router)
    return app


app = create_app()
