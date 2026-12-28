"""Versioned label set: the human corrections of the triage queue (what the failure-mining review produces).

One JSON line per review, append-only (the history stays; the latest review of a ticket wins). The text is masked
with the same guardrail as the API (`mask_pii`, every IP) before it is written, and the file is 0600 and outside git.
A `version` is derived from the content (ids + labels), so a report always says exactly which reviews it used.

Usage:
    uv run python -m src.ml.relabel.labelset add --text "..." --label "IT Support" --reviewer ana
    uv run python -m src.ml.relabel.labelset import --queue reports/failure_queue.json --reviews reviews.json
    uv run python -m src.ml.relabel.labelset show
`reviews.json` is a list of {"group_id": "<id from the queue>", "label": "<queue>", "reviewer": "<who>"}.
The text of a group comes from `question_masked` of the queue file (only present in an opt-in review log).
"""

import argparse
import hashlib
import json
import logging
import os
import stat
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.config import MAX_TICKET_CHARS, ROOT
from src.guardrails.pii import mask_pii

LABELSET_PATH = ROOT / "data" / "labels" / "relabels.jsonl"
SCHEMA_VERSION = 1
SOURCES = ("manual", "failure_queue")

logger = logging.getLogger(__name__)


class ReviewError(ValueError):
    """A review that cannot be stored (empty text, unknown label, no reviewer)."""


def normalize_text(text: str) -> str:
    return mask_pii(str(text or "").strip(), mask_ip="all").text[:MAX_TICKET_CHARS].strip()


def review_id(masked_text: str) -> str:
    return hashlib.sha256(" ".join(masked_text.lower().split()).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class LabelSet:
    records: list[dict] = field(default_factory=list)  # latest review per id, ordered by id
    skipped_lines: int = 0

    @property
    def version(self) -> str:
        """Content hash: same ids and labels, same version (order, reviewer and timestamps do not matter)."""
        if not self.records:
            return "ls1-empty"
        body = "\n".join(f"{r['id']}\t{r['label']}" for r in self.records)
        return "ls1-" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]

    def __len__(self) -> int:
        return len(self.records)

    def label_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.records:
            counts[record["label"]] = counts.get(record["label"], 0) + 1
        return dict(sorted(counts.items()))


def _write_private_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)  # before any text lands in a file that may have been created looser
        handle.write(line + "\n")


def append_review(
    path: Path,
    text: str,
    label: str,
    reviewer: str,
    valid_labels,
    source: str = "manual",
    source_ref: str | None = None,
    now: datetime | None = None,
) -> dict:
    masked = normalize_text(text)
    if len(masked) < 10:
        raise ReviewError("texto vazio ou curto demais (mínimo 10 caracteres depois da máscara)")
    if label not in set(valid_labels):
        raise ReviewError(f"fila desconhecida: {label!r}")
    if not str(reviewer or "").strip():
        raise ReviewError("informe quem revisou")
    if source not in SOURCES:
        raise ReviewError(f"origem inválida: {source!r}")
    record = {
        "schema_version": SCHEMA_VERSION,
        "id": review_id(masked),
        "text": masked,
        "label": label,
        "reviewer": str(reviewer).strip()[:80],
        "reviewed_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "source": source,
        "source_ref": source_ref,
    }
    _write_private_line(path, json.dumps(record, ensure_ascii=False, sort_keys=True))
    return record


def load_labelset(path: Path = LABELSET_PATH, valid_labels=None) -> LabelSet:
    """Latest review per id. A missing file is an empty set; bad lines and labels outside `valid_labels` are counted."""
    if not path.exists():
        return LabelSet()
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        logger.warning("%s has permissions %s; the label set holds ticket text and should be 0600", path,
                       oct(stat.S_IMODE(path.stat().st_mode)))  # fmt: skip
    valid = set(valid_labels) if valid_labels is not None else None
    latest: dict[str, dict] = {}
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not (isinstance(record["id"], str) and isinstance(record["text"], str) and record["text"].strip()):
                raise ValueError
            if not isinstance(record["label"], str) or (valid is not None and record["label"] not in valid):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            skipped += 1
            continue
        latest[record["id"]] = record  # a later line replaces the earlier review of the same ticket
    return LabelSet([latest[key] for key in sorted(latest)], skipped)


def import_queue_reviews(
    queue: dict, reviews: list[dict], path: Path, valid_labels, now: datetime | None = None
) -> dict:
    """Stores the reviews of queue groups. Groups without `question_masked` cannot become training text: counted."""
    groups = {g.get("group_id"): g for g in queue.get("groups", []) if isinstance(g, dict)}
    stored = no_text = unknown = invalid = 0
    for review in reviews:
        group = groups.get(review.get("group_id"))
        if group is None:
            unknown += 1
            continue
        text = group.get("question_masked")
        if not text:
            no_text += 1
            continue
        try:
            append_review(
                path, text, review.get("label", ""), review.get("reviewer", ""), valid_labels,
                source="failure_queue", source_ref=str(group["group_id"]), now=now,
            )  # fmt: skip
            stored += 1
        except ReviewError:
            invalid += 1
    return {"stored": stored, "group_without_text": no_text, "unknown_group": unknown, "invalid": invalid}


def _valid_labels() -> list[str]:
    from src.ml.preprocessing.dataset import load_processed

    return sorted(load_processed()["label"].unique())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=LABELSET_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("--text", required=True)
    add.add_argument("--label", required=True)
    add.add_argument("--reviewer", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("--queue", type=Path, required=True)
    imp.add_argument("--reviews", type=Path, required=True)
    sub.add_parser("show")
    args = parser.parse_args(argv)
    if args.command == "show":
        labelset = load_labelset(args.path)
        print(json.dumps({"version": labelset.version, "reviews": len(labelset), "by_label": labelset.label_counts(),
                          "skipped_lines": labelset.skipped_lines}, ensure_ascii=False, indent=2))  # fmt: skip
        return 0
    labels = _valid_labels()
    if args.command == "add":
        try:
            record = append_review(args.path, args.text, args.label, args.reviewer, labels)
        except ReviewError as error:
            print(f"Revisão recusada: {error}")
            return 2
        print(f"Gravado {record['id']} -> {record['label']} ({load_labelset(args.path).version})")
        return 0
    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
    print(json.dumps(import_queue_reviews(queue, reviews, args.path, labels), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
