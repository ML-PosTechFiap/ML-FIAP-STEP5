"""Relevance layer: if even the best chunk is not similar enough, the manual does not cover the question and the
LLM is not called (no cost, no chance of an answer made up from the model's general knowledge)."""

from src.guardrails.models import GuardrailResult, Reason


def check_relevance(best_score: float | None, threshold: float) -> GuardrailResult:
    if best_score is None or best_score < threshold:
        return GuardrailResult.block(
            Reason.OUT_OF_SCOPE, "Não encontrei esse assunto no manual. Reformule a pergunta ou fale com o suporte."
        )
    return GuardrailResult.ok()
