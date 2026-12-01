"""Hybrid routing of /chat: decides whether a question goes to the RAG or straight to a non-technical queue.

The stage-1 classifier alone is weak (F1 macro 0.54) and often confuses Technical/Product/IT/Customer Service, so a
clearly technical question ("How do I perform a factory reset on the router?") could be routed to Customer Service.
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
"""

import os
from dataclasses import dataclass

from src.ml.prediction.predictor import Prediction

TOP2_MIN_PROBABILITY = float(os.getenv("ROUTING_TOP2_MIN_PROBABILITY", "0.20"))
MANUAL_MATCH_THRESHOLD = float(os.getenv("ROUTING_MANUAL_MATCH_THRESHOLD", "0.55"))


@dataclass(frozen=True)
class RoutingDecision:
    to_rag: bool
    reason: str  # classifier | classifier_top2 | manual_match | not_technical
    best_score: float | None


def decide_route(
    prediction: Prediction,
    best_score: float | None,
    technical_queues: frozenset[str],
    top2_min_probability: float = TOP2_MIN_PROBABILITY,
    manual_match_threshold: float = MANUAL_MATCH_THRESHOLD,
) -> RoutingDecision:
    if prediction.category in technical_queues:
        return RoutingDecision(True, "classifier", best_score)
    if prediction.alternatives:
        second, probability = prediction.alternatives[0]
        if second in technical_queues and probability >= top2_min_probability:
            return RoutingDecision(True, "classifier_top2", best_score)
    if best_score is not None and best_score >= manual_match_threshold:
        return RoutingDecision(True, "manual_match", best_score)
    return RoutingDecision(False, "not_technical", best_score)
