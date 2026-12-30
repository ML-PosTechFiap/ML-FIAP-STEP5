"""Request and response contracts of the triage endpoint (validated by Pydantic; invalid input returns 422)."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import MAX_TICKET_CHARS


def validate_ticket_text(value: str, subject: str) -> str:
    """Shared rule of /triage and /chat: stripped, not empty, at most MAX_TICKET_CHARS characters."""
    value = value.strip()
    if not value:
        raise ValueError(f"{subject}: o campo não pode ficar vazio.")
    if len(value) > MAX_TICKET_CHARS:
        raise ValueError(f"{subject} tem {len(value)} caracteres; o máximo é {MAX_TICKET_CHARS}.")
    return value


class TicketRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"text": "Our VPN keeps disconnecting every few minutes since the last firmware update of the router."}
            ]
        },
    )

    text: str = Field(
        ...,
        description=f"Texto do chamado (assunto e/ou descrição), de 1 a {MAX_TICKET_CHARS} caracteres.",
    )

    @field_validator("text")
    @classmethod
    def text_not_blank_and_short(cls, value: str) -> str:
        return validate_ticket_text(value, "O texto do chamado")


class CategoryScore(BaseModel):
    category: str
    probability: float = Field(..., ge=0, le=1)


class TriageResponse(BaseModel):
    category: str = Field(..., description="Fila/categoria prevista para o chamado.")
    confidence: float = Field(..., ge=0, le=1, description="Probabilidade estimada da categoria prevista.")
    alternatives: list[CategoryScore] = Field(..., description="Próximas categorias mais prováveis.")
    model_name: str
    model_version: int | None = Field(None, description="Versão no Model Registry do MLflow.")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: int | None = None
    rag_ready: bool = False
    llm_configured: bool = False
    manual_chunks: int | None = None
    index_manifest_hash: str | None = None
    index_documents: int | None = None
