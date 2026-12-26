"""The /chat flow, in order:

0. follow-ups (src/rag/followup.py): when the request has a history, every turn goes through step 1 and 2 too, and a
   follow-up is rewritten into a complete question (deterministic, no LLM); from step 3 on, only the final question
   is used. An ambiguous follow-up stops here and asks for more detail;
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
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from src.guardrails.input_guard import check_injection, check_input
from src.guardrails.models import Reason
from src.guardrails.output_guard import check_output
from src.guardrails.pii import mask_pii
from src.guardrails.relevance import check_relevance
from src.guardrails.scope import check_product_scope
from src.ml.prediction.predictor import TriagePredictor
from src.rag.followup import Turn, resolve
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
    # Set only when the request had a history: the question that went on to the pipeline (masked, maybe rewritten).
    resolved_question: str | None = None
    injection_categories: tuple[str, ...] = ()


FOLLOWUP_AMBIGUOUS_ANSWER = (
    "Não consegui entender a que sua pergunta se refere. Reescreva com mais detalhes, citando o assunto "
    "(por exemplo, o recurso ou o código de erro do roteador)."
)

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


def _as_turn(item: object) -> Turn:
    if isinstance(item, Turn):
        return item
    if isinstance(item, Mapping):
        return Turn(str(item["question"]), str(item.get("answer", "")))
    return Turn(str(item.question), str(item.answer))  # type: ignore[attr-defined]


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

    @staticmethod
    def _guard(text: str):
        """Masks personal data and runs the input guard. The raw text is guarded first: masking rewrites it and must
        never hide an injection; the masked text is checked too, so obfuscation that only masking resolves is seen."""
        masked = mask_pii(text)
        guard = check_input(text)
        if not guard.blocked and masked.text != text:
            guard = check_input(masked.text)
        return masked, guard

    def answer(
        self, question: str, predictor: TriagePredictor, history: Sequence[Turn | Mapping[str, str]] | None = None
    ) -> ChatOutcome:
        timings: dict[str, float] = {}
        flags: list[str] = []
        with _stage(timings, "input_guard"):
            masked, guard = self._guard(question)
            text = masked.text
            found = list(masked.found)
            turns: list[Turn] = []
            # An empty history is no history. Every text of it is untrusted client input and gets its personal data
            # masked. The old QUESTIONS are guarded like the question (they can become part of the rewritten one, so
            # an old injection or banned topic blocks the request). The old ANSWERS are only used to tell which turn
            # has evidence (see src/rag/followup.py): they never become retrieval text, context or prompt, so they are
            # masked but not run through the input guard (an assistant text quoting an attack is not an attack).
            history = list(history) if history else None
            for item in [] if guard.blocked or history is None else history:
                old = _as_turn(item)
                old_question, guard = self._guard(old.question)
                old_answer = mask_pii(old.answer)
                found += old_question.found + old_answer.found
                if guard.blocked:
                    break
                turns.append(Turn(old_question.text, old_answer.text))
            resolution = None
            if not guard.blocked and history is not None:
                resolution = resolve(text, turns, getattr(self.index, "vocabulary", None))
                if resolution.status == "rewritten":
                    # The rewritten question is what the pipeline will read: guard it as a whole, since a fragment
                    # of an old turn and a fragment of the new one may only be an injection together.
                    rewritten_mask, guard = self._guard(resolution.question)
                    text = rewritten_mask.text
                    found += rewritten_mask.found
                    flags.append("FOLLOWUP_REWRITTEN")
        masked_types = sorted(set(found))
        if guard.blocked:
            logger.info("chat blocked reason=%s", guard.reason)
            return ChatOutcome(
                status="blocked",
                answer=guard.message,
                blocked=True,
                reason=guard.reason,
                injection_categories=guard.injection_categories,
                masked_types=masked_types,
                timings=timings,
            )
        if resolution is not None and resolution.status == "ambiguous":
            logger.info("chat followup ambiguous")
            return ChatOutcome(
                status="not_found",
                answer=FOLLOWUP_AMBIGUOUS_ANSWER,
                pii_masked=masked_types,
                flags=(["INPUT_PII_MASKED"] if masked_types else []) + ["FOLLOWUP_AMBIGUOUS"],
                masked_types=masked_types,
                timings=timings,
                resolved_question=text,
            )

        if self.product_scope:
            with _stage(timings, "input_guard"):
                scope = check_product_scope(text, getattr(self.index, "vocabulary", frozenset()))
            if scope.blocked:
                logger.info("chat out_of_scope reason=%s", scope.reason)
                return ChatOutcome(
                    status="out_of_scope",
                    answer=scope.message,
                    reason=scope.reason,
                    pii_masked=masked_types,
                    flags=(["INPUT_PII_MASKED"] if masked_types else []) + flags,
                    masked_types=masked_types,
                    timings=timings,
                    resolved_question=text if history is not None else None,
                )

        with _stage(timings, "triage"):
            prediction = predictor.predict(text)
        outcome = ChatOutcome(
            status="answered",
            answer="",
            category=prediction.category,
            confidence=round(prediction.confidence, 4),
            pii_masked=masked_types,
            flags=(["INPUT_PII_MASKED"] if masked_types else []) + flags,
            masked_types=masked_types,
            timings=timings,
            resolved_question=text if history is not None else None,
        )
        with _stage(timings, "retrieval"):
            hits = self.index.search(text, k=self.top_k)
            outcome.chunks = len(hits)
            outcome.evidence_score = round(max(hit.relevance for hit in hits), 4) if hits else None
            # Retrieved documents are untrusted too. Never send a detected instruction
            # to the model, even if another hit contains legitimate support evidence.
            for hit in hits:
                guard = check_injection(hit.document.page_content, source="rag_chunk")
                if guard.blocked:
                    outcome.status, outcome.answer = "blocked", guard.message
                    outcome.blocked, outcome.reason = True, guard.reason
                    outcome.injection_categories = guard.injection_categories
                    logger.info("chat retrieval blocked reason=%s", guard.reason)
                    return outcome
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
