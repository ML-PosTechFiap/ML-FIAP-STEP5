"""Injection telemetry accepts fixed codes only, never flags, matched text or rule expressions."""

from src.guardrails.injection_detector import INJECTION_CATEGORIES
from src.guardrails.models import Reason

INJECTION_SOURCES = ("user", "rag_chunk")
_SOURCE_BY_REASON = {
    Reason.PROMPT_INJECTION: "user",
    Reason.RETRIEVAL_INJECTION: "rag_chunk",
}


def injection_labels(outcome) -> tuple[str, tuple[str, ...]] | None:
    """One request can match several categories. Unknown/missing codes use the legacy fallback."""
    if not outcome.blocked or outcome.reason not in _SOURCE_BY_REASON:
        return None
    raw = getattr(outcome, "injection_categories", ())
    # Do not coerce arbitrary objects to str: their representation can contain PII.
    raw = raw if isinstance(raw, tuple | list) else ()
    categories = tuple(category for category in INJECTION_CATEGORIES if category in raw)
    return _SOURCE_BY_REASON[outcome.reason], categories or ("legacy_pattern",)


def injection_log_fields(outcome) -> dict:
    labels = injection_labels(outcome)
    if labels is None:
        return {}
    source, categories = labels
    return {"injection_source": source, "injection_categories": list(categories)}
