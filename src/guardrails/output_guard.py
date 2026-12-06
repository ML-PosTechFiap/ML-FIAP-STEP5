"""Output layer: the answer must not leak the system prompt, must not carry personal data and must cite the manual
(or say the manual does not cover the question)."""

import re
from dataclasses import dataclass

from src.guardrails.models import GuardrailResult, Reason
from src.guardrails.pii import mask_pii

_CITATION = re.compile(r"\[(?:page|p\.|página|pagina)\s*(\d+)\s*\]", re.IGNORECASE)
_LEAK_PARAPHRASE = re.compile(
    r"\b(i was told to|my instructions? (say|tell me)|hidden rules?|system rules?)\b", re.IGNORECASE
)
_STOP = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "your",
    "what",
    "when",
    "then",
    "into",
    "only",
    "page",
    "router",
    "must",
    "should",
    "have",
    "been",
}


@dataclass(frozen=True)
class OutputCheck:
    result: GuardrailResult
    text: str


def check_output(
    answer: str,
    system_prompt_markers: list[str],
    not_found_answer: str,
    cited_excerpts: dict[int, str] | None = None,
    policy_refusal: str | None = None,
) -> OutputCheck:
    lowered = answer.lower()
    # The marker as its own words, with any separator: "POLICY REFUSAL", "policy-refusal", "**Policy_Refusal**".
    marker = r"[\s_-]{0,2}".join(
        re.escape(part) for part in re.split(r"[\W_]+", (policy_refusal or "").lower()) if part
    )
    if marker and re.search(rf"(?<![a-z]){marker}(?![a-z])", lowered):
        # The model refused the whole message: nothing of it is shown, not even a legitimate part.
        return OutputCheck(
            GuardrailResult.block(
                Reason.POLICY_REFUSAL, "A pergunta trata de um tema que o assistente de suporte não atende."
            ),
            "",
        )
    if any(marker.lower() in lowered for marker in system_prompt_markers) or _LEAK_PARAPHRASE.search(lowered):
        return OutputCheck(
            GuardrailResult.block(Reason.PROMPT_LEAK, "A resposta foi bloqueada por expor instruções internas."), ""
        )
    masked = mask_pii(answer, mask_ip="public")
    flags = ["OUTPUT_PII_MASKED"] if masked.found else []
    text = masked.text.strip()
    if text == not_found_answer or not_found_answer.lower() in text.lower():
        return OutputCheck(GuardrailResult.ok(flags), not_found_answer)
    citations = [int(page) for page in _CITATION.findall(text)]
    if not citations or (cited_excerpts is not None and any(page not in cited_excerpts for page in citations)):
        return OutputCheck(
            GuardrailResult.block(Reason.UNGROUNDED, "A resposta foi bloqueada por não citar o manual."), ""
        )
    if cited_excerpts is not None:
        cited_text = " ".join(cited_excerpts[page] for page in set(citations))
        answer_terms = {
            word.lower()
            for word in re.findall(r"[a-zA-Z0-9]{3,}", re.sub(_CITATION, "", text))
            if word.lower() not in _STOP
        }
        excerpt_terms = {word.lower() for word in re.findall(r"[a-zA-Z0-9]{3,}", cited_text)}
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", re.sub(_CITATION, "", text)))
        if (
            not answer_terms
            or len(answer_terms & excerpt_terms) / len(answer_terms) < 0.30
            or not numbers.issubset(set(re.findall(r"\b\d+(?:\.\d+)?\b", cited_text)))
        ):
            return OutputCheck(
                GuardrailResult.block(
                    Reason.UNGROUNDED, "A resposta foi retida por falta de suporte no trecho citado."
                ),
                "",
            )
    return OutputCheck(GuardrailResult.ok(flags), text)
