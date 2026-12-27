"""GET /review/failures: read-only view of the precomputed failure queue (scripts/mine_failures.py).

Same access control as /metrics (bearer METRICS_TOKEN, fail closed). It never reads the interaction log: it serves the
already anonymized queue file, passed through an allow-list so that no other key can ever leave."""

import json
import logging
import os
from pathlib import Path

from fastapi import APIRouter, Request

from api.routes.metrics import _check_token

logger = logging.getLogger("support_copilot.api")
router = APIRouter(tags=["observability"])

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DIR = ROOT / "reports"
SUMMARY_KEYS = ("lines_skipped", "interactions", "votes_without_chat_line", "flagged", "groups", "by_type")
GROUP_KEYS = (
    "group_id", "type", "count", "impact", "also_types", "category", "status", "reason", "vote_reasons",
    "question_sha256", "first_ts", "last_ts",
)  # fmt: skip
TEXT_KEY = "question_masked"  # only with FAILURE_QUEUE_INCLUDE_TEXT=1; not guaranteed anonymized (names, addresses)
EXAMPLE_KEYS = ("ref", "question_sha256")
EMPTY = {"schema_version": 1, "available": False, "summary": None, "groups": []}


def _pick(source: dict, keys) -> dict:
    return {key: source.get(key) for key in keys}


def sanitize(queue: dict, include_text: bool = False) -> dict:
    extra = (TEXT_KEY,) if include_text else ()
    groups = []
    for group in queue.get("groups") if isinstance(queue.get("groups"), list) else []:
        if not isinstance(group, dict):
            continue
        item = _pick(group, (*GROUP_KEYS, *extra))
        examples = group.get("examples")
        item["examples"] = (
            [_pick(e, (*EXAMPLE_KEYS, *extra)) for e in examples if isinstance(e, dict)]
            if isinstance(examples, list)
            else []
        )
        groups.append(item)
    summary = queue.get("summary")
    return {
        "schema_version": queue.get("schema_version", 1),
        "available": True,
        "text_included": include_text,
        "summary": _pick(summary if isinstance(summary, dict) else {}, SUMMARY_KEYS),
        "groups": groups,
    }


def queue_path() -> Path | None:
    """FAILURE_QUEUE_PATH, only if it stays inside reports/ (or FAILURE_QUEUE_DIR). Else None."""
    base = Path(os.getenv("FAILURE_QUEUE_DIR", "") or DEFAULT_DIR).resolve()
    given = os.getenv("FAILURE_QUEUE_PATH", "")
    path = (Path(given) if given else base / "failure_queue.json").resolve()
    return path if path.is_relative_to(base) else None


@router.get("/review/failures", summary="Fila de revisão de falhas (somente leitura, anonimizada)")
def failures(request: Request) -> dict:
    _check_token(request, getattr(request.app.state, "metrics_token", ""))
    path = queue_path()
    if path is None:
        logger.warning("review: FAILURE_QUEUE_PATH is outside the allowed directory; ignored")
        return EMPTY
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return sanitize(data, os.getenv("FAILURE_QUEUE_INCLUDE_TEXT", "") == "1")
    except (OSError, ValueError, AttributeError):
        return EMPTY
