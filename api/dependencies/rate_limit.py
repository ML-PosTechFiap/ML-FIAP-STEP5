"""In-memory rate limit for POST /chat (sliding window per client IP).

It is an extra layer for local use and demos. In production the rate limit is the AWS WAF in front of the ALB: this
limiter lives in one process and is not shared between replicas. Logs carry the path and the wait only, never the
client IP or the question.
"""

import ipaddress
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status

logger = logging.getLogger("support_copilot.api")

WINDOW_SECONDS = 60.0
MAX_TRACKED_CLIENTS = 10_000  # hard cap on memory: the least recently seen client is dropped first


class SlidingWindowRateLimiter:
    """At most `limit` hits per `window` seconds for each key. `limit` <= 0 turns the limiter off. Thread-safe."""

    def __init__(
        self,
        limit: int,
        window: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = MAX_TRACKED_CLIENTS,
    ):
        self.limit, self.window, self.clock, self.max_keys = limit, window, clock, max_keys
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()  # ordered by last accepted hit, oldest first
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def __len__(self) -> int:
        return len(self._hits)

    def acquire(self, key: str) -> float:
        """Registers a hit and returns 0, or the seconds to wait (the hit is not counted) when over the limit."""
        if not self.enabled:
            return 0.0
        with self._lock:
            now = self.clock()
            self._evict_stale(now)
            hits = self._hits.get(key)
            if hits is None:
                hits = self._hits[key] = deque()
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(hits[0] + self.window - now, 0.001)
            hits.append(now)
            self._hits.move_to_end(key)
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)
            return 0.0

    def _evict_stale(self, now: float) -> None:
        # Keys are ordered by last accepted hit, so stale ones are always at the front: O(1) per request on average.
        # A key that only has rejected hits keeps its old last hit, so it also expires with its window.
        while self._hits:
            key, hits = next(iter(self._hits.items()))
            if hits and hits[-1] > now - self.window:
                break
            del self._hits[key]


def normalize_ip(value: str) -> str | None:
    """Canonical rate-limit key: IPv4-mapped IPv6 becomes IPv4, the IPv6 zone is dropped and IPv6 is grouped by /64
    (one customer holds a whole /64, so per-address keys would let one host dodge the limit). None if not an IP."""
    try:
        address = ipaddress.ip_address(value.strip().split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return str(address)


def client_ip(request: Request, trusted_proxy_hops: int = 0) -> str:
    """request.client.host by default. X-Forwarded-For is only read when the operator declares how many trusted
    proxies append to it (the entry `hops` from the right is the address seen by the first trusted proxy).
    Repeated X-Forwarded-For lines are joined in order, as proxies append to the last one.

    Run uvicorn with --no-proxy-headers: by default it rewrites client.host from X-Forwarded-For when the peer is
    127.0.0.1, which lets a client forge its key."""
    direct = request.client.host if request.client else "unknown"
    fallback = normalize_ip(direct) or direct
    if trusted_proxy_hops > 0:
        joined = ",".join(request.headers.getlist("x-forwarded-for"))
        parts = [part.strip() for part in joined.split(",") if part.strip()]
        if len(parts) >= trusted_proxy_hops:
            candidate = normalize_ip(parts[-trusted_proxy_hops])
            if candidate:
                return candidate
    return fallback


async def limit_chat_requests(request: Request) -> None:
    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "chat_rate_limiter", None)
    if limiter is None or not limiter.enabled:
        return
    wait = limiter.acquire(client_ip(request, getattr(request.app.state, "trusted_proxy_hops", 0)))
    if wait > 0:
        retry_after = max(1, math.ceil(wait))
        logger.warning("rate limit exceeded path=%s retry_after=%ss", request.url.path, retry_after)
        metrics = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.rate_limited.inc()
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Muitas requisições. Tente novamente em {retry_after} s.",
            headers={"Retry-After": str(retry_after)},
        )
