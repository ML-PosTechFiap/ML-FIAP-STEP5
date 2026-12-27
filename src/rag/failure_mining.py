"""Failure mining: turns the anonymous interaction/feedback JSONL into a ranked review queue. Offline, no LLM, no keys.

Input: the lines of src/observability/interactions.py (chat lines and vote lines, joined by request_id). The standard
log has NO question text, by design. A review log may add two opt-in keys per chat line: `question` (raw text, only
read here, masked and hashed before anything leaves this module) and `groundedness` (0..1). Without `question` the
items are grouped by a structural signature and carry no text at all.

Output (build_queue): masked question (PII masker of the guardrails, unchanged) + sha256 of the MASKED text + a hash
of the request id. Raw question, raw request id, free text and the voter's reason never appear in the result.
Deterministic: no clock, no randomness; groups and items are sorted by explicit keys.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from src.config import EVIDENCE_THRESHOLD
from src.guardrails.pii import mask_pii

logger = logging.getLogger("support_copilot.failure_mining")
ROOT = Path(__file__).resolve().parent.parent.parent
LATENCY_BUDGET_FILE = ROOT / "data" / "eval" / "latency_budget.json"

# Priority order = the primary type of an interaction; weight = impact per interaction.
FAILURE_TYPES = (
    "injection_blocked",
    "negative_vote",
    "low_groundedness",
    "out_of_scope_high_confidence",
    "low_evidence",
    "latency_over_budget",
)
WEIGHTS = {
    "injection_blocked": 5,
    "negative_vote": 4,
    "low_groundedness": 3,
    "out_of_scope_high_confidence": 3,
    "low_evidence": 2,
    "latency_over_budget": 1,
}
INJECTION_REASONS = frozenset({"INPUT_PROMPT_INJECTION", "RETRIEVAL_PROMPT_INJECTION"})
VOTE_REASONS = frozenset({"incorrect", "incomplete", "not_in_manual", "off_topic", "other"})
HIGH_CONFIDENCE = 0.8
GROUNDEDNESS_MIN = 0.5
SIMILARITY = 0.6  # token Jaccard of the masked questions
MAX_QUESTION_CHARS = 200
MAX_EXAMPLES = 5
PENDING = "pendente de rótulo humano"


@dataclass(frozen=True)
class Thresholds:
    evidence: float = EVIDENCE_THRESHOLD
    high_confidence: float = HIGH_CONFIDENCE
    groundedness: float = GROUNDEDNESS_MIN
    latency_ms: float | None = None  # None: sum of the p95 stage budgets of data/eval/latency_budget.json (#50)
    similarity: float = SIMILARITY


def latency_budget_ms(path: Path = LATENCY_BUDGET_FILE) -> float:
    stages = json.loads(path.read_text(encoding="utf-8"))["stages_ms"]
    return round(sum(float(v["p95"]) for v in stages.values()), 3)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _num(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def read_log(lines: Iterable[str]) -> tuple[list[dict], int]:
    """JSON objects of the lines; blank lines are ignored, corrupt or non-object lines are skipped and counted."""
    rows, skipped = [], 0
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as error:
            skipped += 1
            logger.warning("failure mining: line %d skipped, invalid JSON (%s)", number, type(error).__name__)
            continue
        if isinstance(raw, dict):
            rows.append(raw)
        else:
            skipped += 1
            logger.warning("failure mining: line %d skipped, not a JSON object", number)
    return rows, skipped


def read_files(paths: Iterable[Path]) -> tuple[list[dict], int]:
    rows, skipped, files = [], 0, 0
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        files += 1
        text = path.read_bytes().decode("utf-8", errors="replace")
        part, bad = read_log(text.splitlines())
        rows += part
        skipped += bad
    return rows, skipped


# Brazilian identifiers the shared masker does not know. Kept here so the guardrail masker stays untouched.
_CEP = re.compile(r"(?<!\d)\d{5}-\d{3}(?!\d)")
_RG = re.compile(r"(?<![\w.])\d{1,2}\.\d{3}\.\d{3}-?[\dXx](?![\w])")
_PLATE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{3}-?\d[A-Za-z0-9]\d{2}(?![A-Za-z0-9])")


def mask_question(question: str) -> str:
    masked = mask_pii(question, mask_ip="all").text
    masked = _RG.sub("[RG]", _CEP.sub("[CEP]", masked))
    masked = _PLATE.sub("[PLACA]", masked)
    masked = " ".join(masked.split())
    return masked[:MAX_QUESTION_CHARS]


_TOKEN = re.compile(r"[a-z0-9\[\]]+")


def tokens(masked: str) -> frozenset[str]:
    folded = unicodedata.normalize("NFKD", masked.lower()).encode("ascii", "ignore").decode()
    return frozenset(t for t in _TOKEN.findall(folded) if len(t) > 1)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def classify(row: Mapping, vote: str | None, thresholds: Thresholds, budget_ms: float) -> list[str]:
    """Every failure type that applies, in priority order. Empty list: not a failure."""
    found: list[str] = []
    status, reason = row.get("status"), row.get("reason")
    if reason in INJECTION_REASONS:
        found.append("injection_blocked")
    if vote == "down":
        found.append("negative_vote")
    grounded = _num(row.get("groundedness"))
    if (grounded is not None and grounded < thresholds.groundedness) or reason == "OUTPUT_WITHOUT_SOURCES":
        found.append("low_groundedness")
    confidence = _num(row.get("confidence"))
    if status == "out_of_scope" and confidence is not None and confidence >= thresholds.high_confidence:
        found.append("out_of_scope_high_confidence")
    evidence = _num(row.get("evidence_score"))
    if evidence is not None and evidence < thresholds.evidence and status in {"answered", "not_found", "out_of_scope"}:
        found.append("low_evidence")
    total = _num(row.get("total_ms"))
    if total is not None and total > budget_ms:
        found.append("latency_over_budget")
    return found


@dataclass
class _Item:
    ref: str
    ftype: str
    types: list[str]
    category: str
    status: str
    reason: str
    vote_reason: str | None
    masked: str | None
    qhash: str | None
    toks: frozenset[str]
    ts: str


def _item(row: Mapping, types: list[str], vote_reason: str | None) -> _Item:
    question = row.get("question")
    masked = mask_question(question) if isinstance(question, str) and question.strip() else None
    return _Item(
        ref=sha(str(row.get("request_id")))[:16],
        ftype=types[0],
        types=types,
        category=str(row.get("category") or "none")[:64],
        status=str(row.get("status") or "none")[:32],
        reason=str(row.get("reason") or "none")[:64],
        vote_reason=vote_reason,
        masked=masked,
        qhash=sha(masked) if masked else None,
        toks=tokens(masked) if masked else frozenset(),
        ts=str(row.get("ts") or "")[:32],
    )


def _cluster(items: list[_Item], similarity: float) -> list[list[_Item]]:
    """Greedy, order-stable: an item joins the first group whose seed it resembles (exact hash, or token Jaccard)."""
    groups: list[list[_Item]] = []
    for item in sorted(items, key=lambda i: (i.masked or "", i.ref)):
        for group in groups:
            seed = group[0]
            if item.masked is None or seed.masked is None:
                same = (
                    item.masked is None
                    and seed.masked is None
                    and (item.category, item.reason, item.status)
                    == (
                        seed.category,
                        seed.reason,
                        seed.status,
                    )
                )
            else:
                same = item.qhash == seed.qhash or jaccard(item.toks, seed.toks) >= similarity
            if same:
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def build_queue(rows: list[dict], skipped_lines: int = 0, thresholds: Thresholds | None = None) -> dict:
    thresholds = thresholds or Thresholds()
    budget = thresholds.latency_ms if thresholds.latency_ms is not None else latency_budget_ms()
    votes: dict[str, tuple[str, str | None]] = {}
    chats: dict[str, dict] = {}
    vote_only = 0
    for row in rows:
        rid = row.get("request_id")
        if not isinstance(rid, str) or not rid:
            skipped_lines += 1
            continue
        if row.get("feedback_vote") in ("up", "down"):
            votes.setdefault(rid, (row["feedback_vote"], row.get("feedback_reason")))
        elif row.get("feedback_vote") is None and rid not in chats:
            chats[rid] = row
        else:
            skipped_lines += 1
    interactions = dict(chats)
    for rid in votes.keys() - chats.keys():  # a vote whose chat line is not in the files: the vote line carries scores
        interactions[rid] = {"request_id": rid, **{k: v for k, v in _vote_line(rows, rid).items()}}
        vote_only += 1

    items: list[_Item] = []
    for rid in sorted(interactions):
        row = interactions[rid]
        vote, reason = votes.get(rid, (None, None))
        types = classify(row, vote, thresholds, budget)
        if types:
            items.append(_item(row, types, reason if reason in VOTE_REASONS else None))

    groups = []
    for ftype in FAILURE_TYPES:
        for members in _cluster([i for i in items if i.ftype == ftype], thresholds.similarity):
            members.sort(key=lambda i: (i.ts, i.ref))
            seed = members[0]
            signature = f"{seed.qhash or ''}|{seed.category}|{seed.status}|{seed.reason}"
            key = sha(f"{ftype}|{signature}")  # the type is part of the id: one question can fail in two ways
            groups.append(
                {
                    "group_id": key[:12],
                    "type": ftype,
                    "count": len(members),
                    "impact": len(members) * WEIGHTS[ftype],
                    "also_types": sorted({t for m in members for t in m.types if t != ftype}),
                    "category": Counter(m.category for m in members).most_common(1)[0][0],
                    "status": seed.status,
                    "reason": seed.reason,
                    "vote_reasons": dict(sorted(Counter(m.vote_reason for m in members if m.vote_reason).items())),
                    "question_masked": seed.masked,
                    "question_sha256": seed.qhash,
                    "first_ts": members[0].ts,
                    "last_ts": members[-1].ts,
                    "examples": [
                        {"ref": m.ref, "question_masked": m.masked, "question_sha256": m.qhash}
                        for m in members[:MAX_EXAMPLES]
                    ],
                }
            )
    groups.sort(key=lambda g: (-g["impact"], FAILURE_TYPES.index(g["type"]), -g["count"], g["group_id"]))
    by_type = {t: sum(g["count"] for g in groups if g["type"] == t) for t in FAILURE_TYPES}
    return {
        "schema_version": 1,
        "summary": {
            "lines_skipped": skipped_lines,
            "interactions": len(interactions),
            "votes_without_chat_line": vote_only,
            "flagged": len(items),
            "groups": len(groups),
            "by_type": by_type,
        },
        "thresholds": {
            "evidence": thresholds.evidence,
            "high_confidence": thresholds.high_confidence,
            "groundedness": thresholds.groundedness,
            "latency_ms": budget,
            "similarity": thresholds.similarity,
        },
        "groups": groups,
    }


def _vote_line(rows: list[dict], rid: str) -> dict:
    for row in rows:
        if row.get("request_id") == rid and row.get("feedback_vote") in ("up", "down"):
            return {k: row.get(k) for k in ("ts", "category", "best_score", "evidence_score")}
    return {}


def build_candidates(queue: Mapping) -> list[dict]:
    """Scenarios in the shape of data/eval/e2e_scenarios.json, one per group that has a masked question.

    They are NOT valid for the gate: `category` is "pending" (not one of e2e_eval.CATEGORIES, so load_scenarios rejects
    the file) and there is no `expect`. A person labels them and copies the labelled ones to e2e_scenarios.json."""
    out = []
    for group in queue["groups"]:
        if not group["question_masked"]:
            continue
        out.append(
            {
                "id": f"cand-{group['group_id']}",
                "category": "pending",
                "question": group["question_masked"],
                "review_status": PENDING,
                "source": {
                    "failure_type": group["type"],
                    "count": group["count"],
                    "question_sha256": group["question_sha256"],
                },
            }
        )
    return out


def write_private(path: Path, text: str) -> None:
    """Writes with mode 0600 (owner only): the files hold masked questions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, 0o600)


def dumps(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
