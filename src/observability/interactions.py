"""Anonymous interaction log: one JSON line per /chat request, with numbers and codes only.

What is NOT here, by design: the question, the masked question, the answer, the excerpts, the IP, any hash of the
text. The question is reduced to shape descriptors (length, words, share of capitals and of symbols) that the drift
job compares between periods. Off by default: set INTERACTION_LOG_PATH to turn it on.
"""

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("support_copilot.interactions")

# The only keys of a line. The reader of the log (src/monitoring/interactions.py) keeps just these.
FIELDS = (
    "ts",
    "request_id",
    "status",
    "reason",
    "category",
    "confidence",
    "to_rag",
    "routing_reason",
    "best_score",
    "evidence_score",
    "chunks",
    "pii_count",
    "pii_types",
    "char_count",
    "word_count",
    "uppercase_ratio",
    "symbol_ratio",
    "total_ms",
    "stage_ms",
    "llm",
    "feedback_vote",
    "feedback_reason",
)
_COMMON_PUNCTUATION = set(".,;:!?'\"-()/@_")


def question_shape(question: str) -> dict[str, float]:
    """Length, word count and the share of capitals and symbols of the question. Numbers only."""
    letters = [char for char in question if char.isalpha()]
    symbols = [char for char in question if not (char.isalnum() or char.isspace() or char in _COMMON_PUNCTUATION)]
    return {
        "char_count": len(question),
        "word_count": len(question.split()),
        "uppercase_ratio": round(sum(char.isupper() for char in letters) / len(letters), 4) if letters else 0.0,
        "symbol_ratio": round(len(symbols) / len(question), 4) if question else 0.0,
    }


def build_record(request_id: str, question: str, outcome, total_seconds: float, llm: str = "") -> dict:
    """The line of one request: numbers and codes of the outcome; the question only goes through question_shape."""
    routing = outcome.routing
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "request_id": request_id,
        "status": outcome.status,
        "reason": outcome.reason.value if outcome.reason else None,
        "category": outcome.category,
        "confidence": outcome.confidence,
        "to_rag": routing.to_rag if routing else None,
        "routing_reason": routing.reason if routing else None,
        "best_score": routing.best_score if routing else None,
        "evidence_score": outcome.evidence_score,
        "chunks": outcome.chunks,
        "pii_count": len(outcome.masked_types),
        "pii_types": sorted(set(outcome.masked_types)),
        **question_shape(question),
        "total_ms": round(total_seconds * 1000, 2),
        "stage_ms": {stage: round(seconds * 1000, 2) for stage, seconds in outcome.timings.items()},
        "llm": llm,
    }
    return {key: record.get(key) for key in FIELDS}  # vote keys stay empty on a chat line


class InteractionLog:
    """Appends records to a JSONL file. A failure to write never breaks /chat: it is logged (without the record)."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps({key: record.get(key) for key in FIELDS}, ensure_ascii=False)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError as error:
            logger.warning("interaction log not written: %s", type(error).__name__)


def build_feedback_record(request_id: str, vote: str, reason: str | None, entry) -> dict:
    """The line of one vote: request id, vote, reason code, intent and scores. No text of any kind."""
    return {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "request_id": request_id,
        "category": entry.category,
        "best_score": entry.best_score,
        "evidence_score": entry.evidence_score,
        "feedback_vote": vote,
        "feedback_reason": reason,
    }


def interaction_log_from_env() -> InteractionLog | None:
    path = os.getenv("INTERACTION_LOG_PATH", "").strip()
    return InteractionLog(Path(path)) if path else None
