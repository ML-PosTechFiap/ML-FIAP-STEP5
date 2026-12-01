import logging

from fastapi.testclient import TestClient

from api.main import create_app
from src.config import TECHNICAL_QUEUES
from src.rag.service import SupportChatService
from tests.fakes import RecordingChatModel

QUESTION = {"question": "How do I factory reset the router with the reset button?"}


class FakeClock:
    def __init__(self):
        self.now = 5000.0

    def __call__(self):
        return self.now


def make_app(toy_model_path, manual_index, limit, clock=None, hops=0):
    def factory():
        llm = RecordingChatModel(answers=["Hold the RESET button for 10 seconds [page 10]."] * 50)
        return SupportChatService(manual_index, llm, TECHNICAL_QUEUES, top_k=4, relevance_threshold=0.2)

    return create_app(
        toy_model_path,
        chat_service_factory=factory,
        chat_rate_limit_per_minute=limit,
        trusted_proxy_hops=hops,
        clock=clock or FakeClock(),
    )


def test_limit_reached_returns_429_with_retry_after(toy_model_path, manual_index):
    clock = FakeClock()
    with TestClient(make_app(toy_model_path, manual_index, 2, clock)) as client:
        assert [client.post("/chat", json=QUESTION).status_code for _ in range(2)] == [200, 200]
        clock.now += 20
        response = client.post("/chat", json=QUESTION)
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "40"
    assert response.json() == {"detail": "Muitas requisições. Tente novamente em 40 s."}
    assert "X-Request-ID" in response.headers


def test_window_restarts_without_sleeping(toy_model_path, manual_index):
    clock = FakeClock()
    with TestClient(make_app(toy_model_path, manual_index, 1, clock)) as client:
        assert client.post("/chat", json=QUESTION).status_code == 200
        assert client.post("/chat", json=QUESTION).status_code == 429
        clock.now += 61
        assert client.post("/chat", json=QUESTION).status_code == 200


def test_zero_turns_the_limit_off(toy_model_path, manual_index):
    with TestClient(make_app(toy_model_path, manual_index, 0)) as client:
        assert {client.post("/chat", json=QUESTION).status_code for _ in range(40)} == {200}


def test_different_ips_are_independent(toy_model_path, manual_index):
    app = make_app(toy_model_path, manual_index, 1)
    with (
        TestClient(app, client=("198.51.100.1", 5000)) as first,
        TestClient(app, client=("198.51.100.2", 5000)) as second,
    ):
        assert first.post("/chat", json=QUESTION).status_code == 200
        assert first.post("/chat", json=QUESTION).status_code == 429
        assert second.post("/chat", json=QUESTION).status_code == 200


def test_x_forwarded_for_is_ignored_by_default_and_used_when_declared(toy_model_path, manual_index):
    def post(client, forwarded):
        return client.post("/chat", json=QUESTION, headers={"X-Forwarded-For": forwarded}).status_code

    with TestClient(make_app(toy_model_path, manual_index, 1)) as client:
        assert post(client, "1.1.1.1") == 200
        assert post(client, "2.2.2.2") == 429  # spoofing the header does not buy a new bucket
    with TestClient(make_app(toy_model_path, manual_index, 1, hops=1)) as client:
        assert post(client, "9.9.9.9, 1.1.1.1") == 200
        assert post(client, "9.9.9.9, 2.2.2.2") == 200  # the proxy saw another client
        assert post(client, "8.8.8.8, 1.1.1.1") == 429


def test_health_and_triage_are_not_limited(toy_model_path, manual_index):
    with TestClient(make_app(toy_model_path, manual_index, 1)) as client:
        assert client.post("/chat", json=QUESTION).status_code == 200
        assert client.post("/chat", json=QUESTION).status_code == 429
        assert {client.get("/health").status_code for _ in range(10)} == {200}
        assert {client.post("/triage", json={"text": "vpn drops"}).status_code for _ in range(5)} == {200}


def test_invalid_requests_also_count_and_rate_limit_comes_before_503(toy_model_path):
    app = create_app(toy_model_path, chat_service_factory=None, chat_rate_limit_per_minute=1)
    with TestClient(app) as client:
        assert client.post("/chat", json=QUESTION).status_code == 503
        assert client.post("/chat", json=QUESTION).status_code == 429


def test_429_is_logged_without_ip_or_question(toy_model_path, manual_index, caplog):
    with TestClient(make_app(toy_model_path, manual_index, 1), client=("203.0.113.77", 5000)) as client:
        client.post("/chat", json=QUESTION)
        with caplog.at_level(logging.WARNING, logger="support_copilot.api"):
            client.post("/chat", json=QUESTION)
    assert "rate limit exceeded path=/chat" in caplog.text
    assert "203.0.113.77" not in caplog.text and "factory reset" not in caplog.text
