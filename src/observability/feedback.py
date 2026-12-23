"""Feedback on answers (thumbs up/down): a bounded, in-memory index of recent /chat requests.

What is kept per request id: the intent (category), the evidence scores and the vote. Never the question, the answer or
anything the user typed. The index is what makes POST /feedback safe: an id that /chat never issued (or already
forgotten) is ignored instead of counted, and a second vote for the same id does not count again.
"""

import threading
from collections import OrderedDict
from dataclasses import dataclass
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

    def claim(self, request_id: str) -> tuple[FeedbackResult, _Entry | None]:
        """Marks the first vote of a known request. Unknown id: ignored. Already voted: duplicate."""
        with self._lock:
            entry = self._items.get(request_id)
            if entry is None:
                return "ignored", None
            if entry.voted:
                return "duplicate", entry
            entry.voted = True
            return "recorded", entry
