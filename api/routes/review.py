"""GET /review/failures: read-only view of the precomputed failure queue (scripts/mine_failures.py).

Same access control as /metrics (bearer METRICS_TOKEN, fail closed). It never reads the interaction log: it serves the
already anonymized queue file, passed through an allow-list so that no other key can ever leave."""

import json
import os
from pathlib import Path

from fastapi import APIRouter, Request

from api.routes.metrics import _check_token

router = APIRouter(tags=["observability"])

DEFAULT_QUEUE = Path(__file__).resolve().parent.parent.parent / "reports" / "failure_queue.json"
SUMMARY_KEYS = ("lines_skipped", "interactions", "votes_without_chat_line", "flagged", "groups", "by_type")
GROUP_KEYS = (
    "group_id", "type", "count", "impact", "also_types", "category", "status", "reason", "vote_reasons",
    "question_masked", "question_sha256", "first_ts", "last_ts",
)  # fmt: skip
EXAMPLE_KEYS = ("ref", "question_masked", "question_sha256")
EMPTY = {"schema_version": 1, "available": False, "summary": None, "groups": []}


def _pick(source: dict, keys) -> dict:
    return {key: source.get(key) for key in keys}


def sanitize(queue: dict) -> dict:
    groups = []
    for group in queue.get("groups", []):
        item = _pick(group, GROUP_KEYS)
        item["examples"] = [_pick(e, EXAMPLE_KEYS) for e in group.get("examples", [])]
        groups.append(item)
    return {
        "schema_version": queue.get("schema_version", 1),
        "available": True,
        "summary": _pick(queue.get("summary", {}), SUMMARY_KEYS),
        "groups": groups,
    }


@router.get("/review/failures", summary="Fila de revisão de falhas (somente leitura, anonimizada)")
def failures(request: Request) -> dict:
    _check_token(request, getattr(request.app.state, "metrics_token", ""))
    path = Path(os.getenv("FAILURE_QUEUE_PATH", "") or DEFAULT_QUEUE)
    try:
        return sanitize(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, AttributeError):
        return EMPTY
