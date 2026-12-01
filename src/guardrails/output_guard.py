"""Output layer: the answer must not leak the system prompt, must not carry personal data and must cite the manual
(or say the manual does not cover the question)."""

import re
from dataclasses import dataclass

from src.guardrails.models import GuardrailResult, Reason
from src.guardrails.pii import mask_pii

_CITATION = re.compile(r"\[(?:page|p\.|página|pagina)\s*\d+", re.IGNORECASE)


@dataclass(frozen=True)
class OutputCheck:
    result: GuardrailResult
    text: str


def check_output(answer: str, system_prompt_markers: list[str], not_found_answer: str) -> OutputCheck:
    lowered = answer.lower()
    if any(marker.lower() in lowered for marker in system_prompt_markers):
        return OutputCheck(
            GuardrailResult.block(Reason.PROMPT_LEAK, "A resposta foi bloqueada por expor instruções internas."), ""
        )
    masked = mask_pii(answer, mask_ip="public")
    flags = ["OUTPUT_PII_MASKED"] if masked.found else []
    text = masked.text.strip()
    if text == not_found_answer or not_found_answer.lower() in text.lower():
        return OutputCheck(GuardrailResult.ok(flags), not_found_answer)
    if not _CITATION.search(text):
        return OutputCheck(
            GuardrailResult.block(Reason.UNGROUNDED, "A resposta foi bloqueada por não citar o manual."), ""
        )
    return OutputCheck(GuardrailResult.ok(flags), text)
