import threading

from starlette.requests import Request

from api.dependencies.rate_limit import SlidingWindowRateLimiter, client_ip


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_hits_over_the_limit_are_rejected_with_the_wait():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, window=60, clock=clock)
    assert limiter.acquire("a") == 0 and limiter.acquire("a") == 0
    clock.now += 10
    assert limiter.acquire("a") == 50  # the oldest hit leaves the window in 50 s


def test_window_slides_and_restarts():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, window=60, clock=clock)
    limiter.acquire("a")
    clock.now += 30
    limiter.acquire("a")
    assert limiter.acquire("a") > 0
    clock.now += 30  # the first hit is now 60 s old: one slot is free again, but not two
    assert limiter.acquire("a") == 0 and limiter.acquire("a") > 0
    clock.now += 61
    assert limiter.acquire("a") == 0 and limiter.acquire("a") == 0


def test_rejected_hits_are_not_counted():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(1, window=60, clock=clock)
    limiter.acquire("a")
    for _ in range(5):
        clock.now += 1
        assert limiter.acquire("a") > 0
    clock.now += 56  # 61 s after the only accepted hit
    assert limiter.acquire("a") == 0


def test_zero_disables_the_limiter():
    limiter = SlidingWindowRateLimiter(0, clock=FakeClock())
    assert not limiter.enabled
    assert all(limiter.acquire("a") == 0 for _ in range(1000)) and len(limiter) == 0


def test_keys_are_independent():
    limiter = SlidingWindowRateLimiter(1, clock=FakeClock())
    assert limiter.acquire("a") == 0 and limiter.acquire("b") == 0
    assert limiter.acquire("a") > 0


def test_stale_keys_are_dropped_and_memory_is_capped():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(5, window=60, clock=clock, max_keys=100)
    for index in range(50):
        limiter.acquire(f"ip-{index}")
    clock.now += 61
    limiter.acquire("fresh")
    assert len(limiter) == 1  # the 50 old clients were swept
    for index in range(500):
        limiter.acquire(f"flood-{index}")
    assert len(limiter) == 100


def test_thread_safe_under_concurrency():
    limiter = SlidingWindowRateLimiter(50, window=60, clock=FakeClock())
    accepted = []

    def worker():
        accepted.extend(limiter.acquire("same") == 0 for _ in range(20))

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(accepted) == 50 and len(accepted) == 200


def make_request(host="10.0.0.5", forwarded=None):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "headers": headers, "client": (host, 1234) if host else None})


def test_client_ip_ignores_x_forwarded_for_by_default():
    assert client_ip(make_request(forwarded="1.2.3.4")) == "10.0.0.5"
    assert client_ip(make_request(host=None)) == "unknown"


def test_client_ip_trusts_only_the_declared_proxy_hops():
    request = make_request(
        forwarded="6.6.6.6, 203.0.113.9"
    )  # the client forged the first entry; the ALB added the last
    assert client_ip(request, trusted_proxy_hops=1) == "203.0.113.9"
    assert client_ip(request, trusted_proxy_hops=2) == "6.6.6.6"
    assert client_ip(request, trusted_proxy_hops=3) == "10.0.0.5"  # fewer entries than hops: fall back to the socket
    assert client_ip(make_request(forwarded="not-an-ip"), trusted_proxy_hops=1) == "10.0.0.5"
    assert client_ip(make_request(), trusted_proxy_hops=1) == "10.0.0.5"
