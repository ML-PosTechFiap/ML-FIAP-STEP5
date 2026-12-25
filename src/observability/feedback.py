"""Feedback index implementations: durable SQLite for the API, memory for isolated callers.

What is kept per request id: the intent (category), the evidence scores and the vote. Never the question, the answer or
anything the user typed. The index is what makes POST /feedback safe: an id that /chat never issued (or already
forgotten) is ignored instead of counted, and a second vote for the same id does not count again.
"""

import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MAX_TRACKED_REQUESTS = 5_000  # hard cap on memory: the oldest request is forgotten first
VOTES = ("up", "down")

FeedbackResult = Literal["recorded", "duplicate", "ignored"]


@dataclass
class _Entry:
    category: str | None
    best_score: float | None
    evidence_score: float | None
    voted: bool = False


class RecentInteractions:
    def __init__(self, max_items: int = MAX_TRACKED_REQUESTS) -> None:
        self.max_items = max_items
        self._items: OrderedDict[str, _Entry] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def remember(self, request_id: str, category: str | None, best_score: float | None, evidence_score: float | None):
        if not request_id or request_id == "-":
            return
        with self._lock:
            if request_id in self._items:  # a repeated id (e.g. a client-chosen X-Request-ID) must not reset `voted`
                return
            self._items[request_id] = _Entry(category, best_score, evidence_score)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def claim(self, request_id: str, vote=None, reason=None) -> tuple[FeedbackResult, _Entry | None]:
        """Marks the first vote of a known request. Unknown id: ignored. Already voted: duplicate."""
        with self._lock:
            entry = self._items.get(request_id)
            if entry is None:
                return "ignored", None
            if entry.voted:
                return "duplicate", entry
            entry.voted = True
            return "recorded", entry


class PersistentInteractions:
    """SQLite index shared by workers on one host via a persistent local volume.

    Each operation uses its own connection. BEGIN IMMEDIATE serializes claims across
    processes. No prompt, answer or free text is stored. Not for network filesystems.
    """

    def __init__(self, path: str | Path, max_items: int = MAX_TRACKED_REQUESTS) -> None:
        if not str(path).strip() or str(path) == ":memory:":
            raise ValueError("Feedback requires a persistent SQLite file")
        if max_items < 1:
            raise ValueError("max_items must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_items = max_items
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS feedback (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL UNIQUE,
                category TEXT, best_score REAL, evidence_score REAL,
                voted INTEGER NOT NULL DEFAULT 0, vote TEXT, reason TEXT)""")

    @contextmanager
    def _connect(self):
        # sqlite3's connection context commits/rolls back, but does not close the connection.
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def __len__(self) -> int:
        with self._connect() as db:
            return db.execute("SELECT count(*) FROM feedback").fetchone()[0]

    def remember(self, request_id, category, best_score, evidence_score):
        if not request_id or request_id == "-":
            return
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR IGNORE INTO feedback(request_id,category,best_score,evidence_score) VALUES(?,?,?,?)",
                (request_id, category, best_score, evidence_score),
            )
            db.execute(
                "DELETE FROM feedback WHERE seq NOT IN (SELECT seq FROM feedback ORDER BY seq DESC LIMIT ?)",
                (self.max_items,),
            )

    def claim(self, request_id, vote=None, reason=None):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT category,best_score,evidence_score,voted FROM feedback WHERE request_id=?", (request_id,)
            ).fetchone()
            if row is None:
                return "ignored", None
            entry = _Entry(row[0], row[1], row[2], bool(row[3]))
            if entry.voted:
                return "duplicate", entry
            db.execute("UPDATE feedback SET voted=1,vote=?,reason=? WHERE request_id=?", (vote, reason, request_id))
            entry.voted = True
            return "recorded", entry
