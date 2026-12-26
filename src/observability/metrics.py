"""Prometheus metrics of /chat, in a registry of their own (one per app, so tests start from zero).

Labels are fixed vocabularies only (status, guardrail reason code, stage name, PII type). Nothing the user wrote.
"""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from src.observability.feedback import VOTES, RecentInteractions
from src.observability.guardrails import INJECTION_CATEGORIES, INJECTION_SOURCES, injection_labels
from src.observability.logging import request_id_var

STAGES = ("input_guard", "triage", "retrieval", "generation", "output_guard")
STATUSES = ("answered", "not_found", "routed", "out_of_scope", "blocked", "unavailable", "error")

_LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
_CHUNK_BUCKETS = (0, 1, 2, 3, 4, 5, 8, 10)
# The evidence score is a cosine plus bonuses, so it can pass 1.0 (src/rag/evidence.py).
_SCORE_BUCKETS = (0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.6)


class ChatMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter("copilot_chat_requests_total", "POST /chat by outcome status.", ["status"], registry=r)
        self.refusals = Counter(
            "copilot_chat_refusals_total",
            "Refusals and blocks by reason code (guardrail reason, ANSWER_NOT_FOUND or FOLLOWUP_AMBIGUOUS).",
            ["reason"],
            registry=r,
        )
        self.rate_limited = Counter(
            "copilot_chat_rate_limited_total", "POST /chat rejected with 429 by the rate limit.", registry=r
        )
        self.injection_blocks = Counter(
            "copilot_prompt_injection_blocks_total",
            "Blocked requests by fixed injection source and category; a request may match several categories.",
            ["source", "category"],
            registry=r,
        )
        self.feedback = Counter(
            "feedback_total", "Thumbs up/down on answers (first vote per request).", ["vote"], registry=r
        )
        self.recent = RecentInteractions()  # request ids /chat answered, so /feedback only counts real ones
        self.stage_seconds = Histogram(
            "copilot_chat_stage_seconds",
            "Latency per pipeline stage (only stages that ran).",
            ["stage"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.request_seconds = Histogram(
            "copilot_chat_request_seconds",
            "End-to-end latency of the /chat handler.",
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.chunks = Histogram(
            "copilot_chat_retrieved_chunks", "Chunks retrieved per request.", buckets=_CHUNK_BUCKETS, registry=r
        )
        self.evidence = Histogram(
            "copilot_chat_evidence_score",
            "Best evidence score of the retrieved excerpts (requests that retrieved).",
            buckets=_SCORE_BUCKETS,
            registry=r,
        )
        self.pii_masked = Counter(
            "copilot_chat_pii_masked_total",
            "Personal data items masked in questions, by type (count only).",
            ["type"],
            registry=r,
        )
        self.rag_ready = Gauge("copilot_rag_ready", "1 when the RAG index is loaded.", registry=r)
        self.llm_configured = Gauge(
            "copilot_llm_configured", "1 when an LLM (or the offline demo) is configured.", registry=r
        )
        self.model_loaded = Gauge("copilot_triage_model_loaded", "1 when the triage model is loaded.", registry=r)
        self.manual_chunks = Gauge("copilot_manual_chunks", "Chunks in the manual index.", registry=r)
        for status in STATUSES:  # series exist from the first scrape, so rate() and absent() behave
            self.requests.labels(status)
        for stage in STAGES:
            self.stage_seconds.labels(stage)
        for vote in VOTES:
            self.feedback.labels(vote)
        for source in INJECTION_SOURCES:
            for category in INJECTION_CATEGORIES:
                self.injection_blocks.labels(source, category)

    def observe_outcome(self, outcome, total_seconds: float) -> None:
        """Records one answered /chat request. `outcome` is a ChatOutcome; only its numbers and codes are read."""
        self.requests.labels(outcome.status).inc()
        if outcome.reason:
            reason = outcome.reason.value
        elif outcome.status == "not_found":
            reason = "FOLLOWUP_AMBIGUOUS" if "FOLLOWUP_AMBIGUOUS" in outcome.flags else "ANSWER_NOT_FOUND"
        else:
            reason = None
        if reason:
            self.refusals.labels(reason).inc()
        injection = injection_labels(outcome)
        if injection is not None:
            source, categories = injection
            for category in categories:
                self.injection_blocks.labels(source, category).inc()
        for stage, seconds in outcome.timings.items():
            self.stage_seconds.labels(stage).observe(seconds)
        self.request_seconds.observe(total_seconds)
        if outcome.routing is not None:  # retrieval ran
            self.chunks.observe(outcome.chunks)
            if outcome.evidence_score is not None:
                self.evidence.observe(outcome.evidence_score)
        for kind in outcome.masked_types:
            self.pii_masked.labels(kind).inc()
        # The middleware sets the request id for the whole request, so /feedback can find this one again.
        self.recent.remember(
            request_id_var.get(),
            outcome.category,
            outcome.routing.best_score if outcome.routing else None,
            outcome.evidence_score,
        )

    def observe_failure(self, status: str, total_seconds: float) -> None:
        self.requests.labels(status).inc()
        self.request_seconds.observe(total_seconds)
