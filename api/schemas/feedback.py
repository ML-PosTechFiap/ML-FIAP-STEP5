"""Contract of POST /feedback: a vote on one answer. No free text: the reason is a fixed code."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FeedbackReason = Literal["incorrect", "incomplete", "not_in_manual", "off_topic", "other"]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"request_id": "3f2a9c1e", "vote": "down", "reason": "incomplete"}]},
    )

    request_id: str = Field(
        ...,
        pattern=r"^[A-Za-z0-9._-]{1,64}$",
        description="Valor do cabeçalho X-Request-ID da resposta do /chat que está sendo avaliada.",
    )
    vote: Literal["up", "down"] = Field(..., description="Polegar para cima ou para baixo.")
    reason: FeedbackReason | None = Field(None, description="Motivo opcional, de uma lista fixa (nunca texto livre).")


class FeedbackResponse(BaseModel):
    status: Literal["recorded", "duplicate", "ignored"] = Field(
        ...,
        description=(
            "recorded: primeiro voto contado. duplicate: este request_id já tinha voto, nada muda. "
            "ignored: request_id desconhecido (nunca emitido pelo /chat ou já esquecido), nada é contado."
        ),
    )
