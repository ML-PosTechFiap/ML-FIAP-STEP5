from fastapi import APIRouter, Request

from api.schemas.triage import HealthResponse
from src.config import VECTORSTORE_DIR
from src.rag.ingestion.manifest import load_manifest

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Estado da API e do modelo")
def health(request: Request) -> HealthResponse:
    predictor = getattr(request.app.state, "predictor", None)
    metadata = predictor.metadata if predictor else {}
    chat = getattr(request.app.state, "chat_service", None)
    manifest = load_manifest(VECTORSTORE_DIR / "index_manifest.json") if chat else None
    manifest_hash = manifest.manifest_hash if manifest else (chat.index.fingerprint or None if chat else None)
    doc_count = manifest.document_count if manifest else None
    return HealthResponse(
        status="ok" if predictor else "degraded",
        model_loaded=predictor is not None,
        model_name=metadata.get("model_name"),
        model_version=metadata.get("registered_version"),
        rag_ready=chat is not None,
        llm_configured=bool(chat and chat.llm_available),
        manual_chunks=chat.index.chunk_count if chat else None,
        index_manifest_hash=manifest_hash,
        index_documents=doc_count,
    )
