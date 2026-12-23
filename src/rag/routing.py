"""Hybrid routing of /chat: decides whether a question goes to the RAG or straight to a non-technical queue.

The stage-1 classifier alone is weak (F1 macro 0.54 with TF-IDF alone, 0.67 with the
embedding SVM; README "Modelo") and often confuses Technical/Product/IT/Customer
Service, so a clearly technical question ("How do I perform a factory reset on the router?") could be routed to
Customer Service.
A question goes to the RAG when ANY of these holds, checked in this order:

1. classifier      — the predicted queue is technical;
2. classifier_top2 — a technical queue is second with probability >= TOP2_MIN_PROBABILITY;
3. manual_match    — the best manual chunk has cosine similarity >= MANUAL_MATCH_THRESHOLD (a "strong" match,
                     well above the relevance threshold of 0.30).

Otherwise the ticket is routed to the predicted queue (reason "not_technical"). The predicted category is always
kept in the response. Calibration (21 manual questions + 11 non-technical tickets, scripts in src/rag/evaluation.py):
- top-2 technical probability: manual questions that need rule 2 have 0.24–0.27; non-technical tickets 0.03–0.19;
- best similarity: manual questions 0.32–0.72; non-technical 0.09–0.50 ("I want to return the router, it arrived
  damaged" = 0.502 is the highest), so the strong threshold is 0.55.

One correction follows the three rules. Reason stays "not_technical" (the API schema is unchanged) and `intent` names
the team: when the RAG was chosen only by the weak classifier signals (1 or 2), the text names a commercial, billing,
delivery or HR intent ("refund", "invoice", "quote", "vacation days", "delivery status") and no sentence of the
manual matches it strongly (evidence below INTENT_MAX_EVIDENCE), the ticket goes to that team. It only turns a RAG
route into a team route for tickets that the manual cannot answer well; a strong match of the manual ("What is the
warranty?") keeps the question in the RAG.
"""

import os
import re
from dataclasses import dataclass

from src.ml.prediction.predictor import Prediction

TOP2_MIN_PROBABILITY = float(os.getenv("ROUTING_TOP2_MIN_PROBABILITY", "0.25"))  # calibrated, see classifier.json
MANUAL_MATCH_THRESHOLD = float(os.getenv("ROUTING_MANUAL_MATCH_THRESHOLD", "0.55"))
INTENT_MAX_EVIDENCE = float(os.getenv("ROUTING_INTENT_MAX_EVIDENCE", "0.70"))

# Ticket intents that the manual does not cover, by the queue they belong to. Whole words and short phrases, in
# English like the manual and the stage-1 data; a text with intents from several queues goes to the one with the
# most matches (ties: the order of this list).
_INTENTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Billing and Payments",
        re.compile(
            r"\b(?:invoices?|billing|billed|bill|charged|charges|refunds?|payments?|paid|credit\s+card|debit\s+card|"
            r"card\s+(?:was\s+)?declined|declined\s+card|subscriptions?|renewals?|renew|receipts?|tax\s+id|"
            r"compensation|reimburse\w*)\b"
        ),
    ),
    (
        "Returns and Exchanges",
        re.compile(r"\b(?:return\s+label|rma|exchanges?)\b|\breturn(?:ing)?\s+(?:the|my|this|it|a)\b"),
    ),
    (
        "Sales and Pre-Sales",
        re.compile(
            r"\b(?:quotes?|quotation|discounts?|bulk|purchase\s+order|pricing|resellers?|distributors?)\b"
            r"|\b\d+\s+(?:units|routers|devices)\b"
        ),
    ),
    (
        "Human Resources",
        re.compile(
            r"\b(?:vacation|holidays?|payroll|salary|salaries|paycheck|pay\s*slip|days\s+off|sick\s+(?:leave|day)|"
            r"parental\s+leave|hr|human\s+resources|employee\s+benefits?|bank\s+details|timesheet)\b"
        ),
    ),
    (
        "Customer Service",
        re.compile(
            r"\b(?:deliver(?:y|ed)?|shipping|shipped|shipment|parcel|tracking\s+number|"
            r"(?:never|not|n't)\s+arrived|has\s+not\s+arrived|arrived\s+(?:late|damaged|broken|without|missing))\b"
            r"|\b(?:my|the)\s+order\b|\border\s+(?:status|number)\b"
        ),
    ),
)


def ticket_intent(text: str) -> str | None:
    """The non-technical queue whose words the text uses most, or None when it uses none of them."""
    lowered = text.casefold()
    best, best_count = None, 0
    for queue, pattern in _INTENTS:
        count = len({match.group(0) for match in pattern.finditer(lowered)})
        if count > best_count:
            best, best_count = queue, count
    return best


@dataclass(frozen=True)
class RoutingDecision:
    to_rag: bool
    reason: str  # classifier | classifier_top2 | manual_match | not_technical (the values of the API schema)
    best_score: float | None
    intent: str | None = None  # the team named by the text, when it overrode a weak RAG route; not in the API


def decide_route(
    prediction: Prediction,
    best_score: float | None,
    technical_queues: frozenset[str],
    top2_min_probability: float = TOP2_MIN_PROBABILITY,
    manual_match_threshold: float = MANUAL_MATCH_THRESHOLD,
    intent: str | None = None,
    relevance: float | None = None,
    intent_max_evidence: float = INTENT_MAX_EVIDENCE,
) -> RoutingDecision:
    """`intent` is the queue named by ticket_intent(text) and `relevance` the best evidence score of the retrieved
    excerpts; without them the three rules above decide alone."""
    weak = None
    if prediction.category in technical_queues:
        weak = "classifier"
    elif prediction.alternatives:
        second, probability = prediction.alternatives[0]
        if second in technical_queues and probability >= top2_min_probability:
            weak = "classifier_top2"
    if weak is not None:
        if intent is not None and relevance is not None and relevance < intent_max_evidence:
            return RoutingDecision(False, "not_technical", best_score, intent)
        return RoutingDecision(True, weak, best_score)
    if best_score is not None and best_score >= manual_match_threshold:
        return RoutingDecision(True, "manual_match", best_score)
    return RoutingDecision(False, "not_technical", best_score)
