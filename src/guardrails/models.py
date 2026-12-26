"""Common result of every guardrail layer. Only the code is logged, never the user's text."""

from dataclasses import dataclass, field
from enum import StrEnum


class Reason(StrEnum):
    BANNED_TOPIC = "INPUT_BANNED_TOPIC"
    PROMPT_INJECTION = "INPUT_PROMPT_INJECTION"
    RETRIEVAL_INJECTION = "RETRIEVAL_PROMPT_INJECTION"
    OUT_OF_SCOPE = "RETRIEVAL_OUT_OF_SCOPE"
    PROMPT_LEAK = "OUTPUT_PROMPT_LEAK"
    POLICY_REFUSAL = "OUTPUT_POLICY_REFUSAL"
    UNGROUNDED = "OUTPUT_WITHOUT_SOURCES"


@dataclass(frozen=True)
class GuardrailResult:
    blocked: bool
    reason: Reason | None = None
    message: str = ""
    flags: list[str] = field(default_factory=list)
    injection_categories: tuple[str, ...] = ()

    @classmethod
    def ok(cls, flags: list[str] | None = None) -> "GuardrailResult":
        return cls(blocked=False, flags=flags or [])

    @classmethod
    def block(
        cls, reason: Reason, message: str, *, injection_categories: tuple[str, ...] = ()
    ) -> "GuardrailResult":
        return cls(blocked=True, reason=reason, message=message, injection_categories=injection_categories)
