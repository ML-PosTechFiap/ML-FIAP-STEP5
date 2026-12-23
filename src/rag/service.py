"""The /chat flow, in order:

1. input guardrails (prompt injection, banned topics) on the raw question — blocked questions stop here;
2. privacy: personal data is masked; from here on only the masked text is used (classifier, retrieval, LLM, logs);
3. triage with the stage-1 classifier and retrieval in the FAISS index of the manuals;
4. hybrid routing (src/rag/routing.py): RAG if the predicted queue is technical, a technical queue is a close
   second, or the manual matches strongly; otherwise the ticket is routed to its team, without the LLM;
5. scope guardrails, no LLM call when one blocks: the question is about another product or brand
   (src/guardrails/scope.py), or no sentence of the retrieved excerpts is similar enough to it (evidence score,
   see src/rag/evidence.py);
6. grounded answer from the LLM (prompt with the excerpts only);
7. output guardrails (prompt leak, personal data, answer without citation).
"""

import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from src.guardrails.input_guard import check_input
from src.guardrails.models import GuardrailResult, Reason
from src.guardrails.output_guard import check_output
from src.guardrails.pii import mask_pii
from src.guardrails.relevance import check_relevance
from src.guardrails.scope import check_product_scope
from src.ml.prediction.predictor import TriagePredictor
from src.rag.generation.llm import LLMUnavailableError
from src.rag.generation.prompt import (
    ANSWER_PROMPT,
    NOT_FOUND_ANSWER,
    POLICY_REFUSAL,
    SYSTEM_PROMPT_MARKERS,
    format_context,
)
from src.rag.retrieval.vectorstore import ManualIndex
from src.rag.routing import (
    INTENT_MAX_EVIDENCE,
    MANUAL_MATCH_THRESHOLD,
    TOP2_MIN_PROBABILITY,
    RoutingDecision,
    decide_route,
    ticket_intent,
)

logger = logging.getLogger("support_copilot.chat")

EXCERPT_CHARS = 220
_CITED_PAGE = re.compile(r"\[page\s*(\d+)", re.IGNORECASE)


@dataclass
class Source:
    source: str
    page: int
    excerpt: str
    score: float


@dataclass
class ChatOutcome:
    status: str  # answered | not_found | routed | out_of_scope | blocked
    answer: str
    category: str | None = None
    confidence: float | None = None
    sources: list[Source] = field(default_factory=list)
    blocked: bool = False
    reason: Reason | None = None
    pii_masked: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    routing: RoutingDecision | None = None
    # Observability (numbers only, never text): seconds per stage that ran (input_guard, triage, retrieval,
    # generation, output_guard), chunks retrieved and the best evidence score (None when nothing was retrieved).
    timings: dict[str, float] = field(default_factory=dict)
    masked_types: list[str] = field(default_factory=list)  # PII types masked, also when the input was then blocked
    chunks: int = 0
    evidence_score: float | None = None


ROUTING_MESSAGES = {
    "Billing and Payments": "Este assunto é de cobrança e pagamentos. Encaminhamos o chamado para a equipe financeira.",
    "Customer Service": "Este assunto é de atendimento ao cliente. Encaminhamos o chamado para o atendimento.",
    "Returns and Exchanges": "Este assunto é de trocas e devoluções. Encaminhamos o chamado para essa equipe.",
    "Sales and Pre-Sales": "Este assunto é comercial. Encaminhamos o chamado para a equipe de vendas.",
    "Human Resources": "Este assunto é de recursos humanos. Encaminhamos o chamado para o RH.",
    "General Inquiry": "Encaminhamos o chamado para a equipe de atendimento geral.",
}


@contextmanager
def _stage(timings: dict[str, float], name: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = time.perf_counter() - started


def _excerpt(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= EXCERPT_CHARS else text[: EXCERPT_CHARS - 1].rsplit(" ", 1)[0] + "…"


class SupportChatService:
    def __init__(
        self,
        index: ManualIndex,
        llm: BaseChatModel | None,
        technical_queues: frozenset[str],
        top_k: int,
        relevance_threshold: float,
        llm_name: str = "",
        top2_min_probability: float = TOP2_MIN_PROBABILITY,
        manual_match_threshold: float = MANUAL_MATCH_THRESHOLD,
        product_scope: bool = True,
        intent_routing: bool = True,
        intent_max_evidence: float = INTENT_MAX_EVIDENCE,
    ):
        self.index = index
        self.llm = llm
        self.technical_queues = technical_queues
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.llm_name = llm_name
        self.top2_min_probability = top2_min_probability
        self.manual_match_threshold = manual_match_threshold
        self.product_scope = product_scope  # False only to measure what the product-scope guardrail adds
        self.intent_max_evidence = intent_max_evidence
        self.intent_routing = intent_routing  # False only to measure what the ticket-intent correction adds

    @property
    def llm_available(self) -> bool:
        return self.llm is not None

    def answer(self, question: str, predictor: TriagePredictor) -> ChatOutcome:
        timings: dict[str, float] = {}
        with _stage(timings, "input_guard"):
            masked = mask_pii(question)
            text = masked.text
            # Guard the raw text first: masking rewrites it and must never hide an injection. The masked text is
            # checked too, so obfuscation that only masking resolves is still seen.
            guard = check_input(question)
            if not guard.blocked and text != question:
                guard = check_input(text)
        if guard.blocked:
            logger.info("chat blocked reason=%s", guard.reason)
            return ChatOutcome(
                status="blocked",
                answer=guard.message,
                blocked=True,
                reason=guard.reason,
                masked_types=masked.found,
                timings=timings,
            )

        with _stage(timings, "triage"):
            prediction = predictor.predict(text)
        outcome = ChatOutcome(
            status="answered",
            answer="",
            category=prediction.category,
            confidence=round(prediction.confidence, 4),
            pii_masked=masked.found,
            flags=["INPUT_PII_MASKED"] if masked.found else [],
            masked_types=masked.found,
            timings=timings,
        )
        with _stage(timings, "retrieval"):
            hits = self.index.search(text, k=self.top_k)
        outcome.chunks = len(hits)
        outcome.evidence_score = round(max(hit.relevance for hit in hits), 4) if hits else None
        intent = ticket_intent(text) if self.intent_routing else None
        outcome.routing = decide_route(
            prediction,
            round(max(hit.score for hit in hits), 4) if hits else None,
            self.technical_queues,
            self.top2_min_probability,
            self.manual_match_threshold,
            intent,
            max(hit.relevance for hit in hits) if hits else None,
            self.intent_max_evidence,
        )
        if not outcome.routing.to_rag:
            # `category` stays the classifier's prediction (the API contract); the intent only picks the team named
            # in the message.
            queue = outcome.routing.intent or outcome.category
            outcome.status = "routed"
            outcome.answer = ROUTING_MESSAGES.get(queue, f"Encaminhado para: {queue}.")
            logger.info("chat routed queue=%s reason=%s", queue, outcome.routing.reason)
            return outcome
        logger.info("chat to_rag reason=%s category=%s", outcome.routing.reason, prediction.category)

        outcome.sources = [Source(h.source, h.page, _excerpt(h.document.page_content), round(h.score, 4)) for h in hits]
        relevance = (
            check_product_scope(text, getattr(self.index, "vocabulary", frozenset()))
            if self.product_scope
            else GuardrailResult.ok()
        )
        if not relevance.blocked:
            relevance = check_relevance(max(hit.relevance for hit in hits) if hits else None, self.relevance_threshold)
        if relevance.blocked:
            outcome.status, outcome.answer, outcome.reason = "out_of_scope", relevance.message, relevance.reason
            outcome.sources = []
            logger.info("chat out_of_scope reason=%s", relevance.reason)
            return outcome

        if self.llm is None:
            raise LLMUnavailableError("LLM não configurado: defina GOOGLE_API_KEY (ou OPENAI_API_KEY e LLM_PROVIDER).")
        with _stage(timings, "generation"):
            raw_answer = (ANSWER_PROMPT | self.llm | StrOutputParser()).invoke(
                {"context": format_context(hits), "question": text}
            )
        cited_excerpts = {hit.page: hit.document.page_content for hit in hits}
        with _stage(timings, "output_guard"):
            checked = check_output(raw_answer, SYSTEM_PROMPT_MARKERS, NOT_FOUND_ANSWER, cited_excerpts, POLICY_REFUSAL)
        outcome.flags += checked.result.flags
        if checked.result.blocked:
            outcome.status, outcome.answer = "blocked", checked.result.message
            outcome.blocked, outcome.reason, outcome.sources = True, checked.result.reason, []
            logger.info("chat output blocked reason=%s", checked.result.reason)
            return outcome
        if checked.text == NOT_FOUND_ANSWER:
            outcome.status, outcome.sources = "not_found", []
        outcome.answer = checked.text
        cited = {int(page) for page in _CITED_PAGE.findall(checked.text)}
        if cited:
            outcome.sources = [source for source in outcome.sources if source.page in cited]
        logger.info("chat %s category=%s", outcome.status, outcome.category)
        return outcome
