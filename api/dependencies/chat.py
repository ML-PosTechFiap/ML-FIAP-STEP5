from fastapi import HTTPException, Request, status

from src.rag.service import SupportChatService


def get_chat_service(request: Request) -> SupportChatService:
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        reason = getattr(request.app.state, "chat_error", "RAG não inicializado.")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"/chat indisponível: {reason}")
    return service
