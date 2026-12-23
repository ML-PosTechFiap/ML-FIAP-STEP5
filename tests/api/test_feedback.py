"""POST /feedback, feedback_total and the optional METRICS_TOKEN, through the real app. Offline, no text stored."""

import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import TECHNICAL_QUEUES
from src.observability.interactions import FIELDS, InteractionLog
from src.rag.service import SupportChatService
from tests.api.test_observability import sample
from tests.fakes import RecordingChatModel

QUESTION = "How do I factory reset the router with the reset button?"


def make_app(toy_model_path, manual_index, **extra):
    def factory():
        llm = RecordingChatModel(answers=["Hold the RESET button for 10 seconds [page 10]."] * 50)
        return SupportChatService(manual_index, llm, TECHNICAL_QUEUES, top_k=4, relevance_threshold=0.2)

    return create_app(toy_model_path, chat_service_factory=factory, **extra)


def ask(client) -> str:
    response = client.post("/chat", json={"question": QUESTION})
    assert response.status_code == 200
    return response.headers["X-Request-ID"]


def votes(client, vote: str) -> float | None:
    return sample(client.get("/metrics").text, "feedback_total", f'{{vote="{vote}"}}')


def test_vote_is_counted_once_and_logged_without_text(toy_model_path, manual_index, tmp_path):
    path = tmp_path / "log.jsonl"
    with TestClient(make_app(toy_model_path, manual_index, interaction_log=InteractionLog(path))) as client:
        assert votes(client, "up") == 0 and votes(client, "down") == 0
        request_id = ask(client)
        body = {"request_id": request_id, "vote": "down", "reason": "incomplete"}
        assert client.post("/feedback", json=body).json() == {"status": "recorded"}
        assert client.post("/feedback", json=body).json() == {"status": "duplicate"}
        # Changing the vote later does not count either: one vote per request id.
        assert client.post("/feedback", json={**body, "vote": "up"}).json() == {"status": "duplicate"}
        assert votes(client, "down") == 1 and votes(client, "up") == 0
    raw = path.read_text()
    lines = [json.loads(line) for line in raw.splitlines()]
    assert [line["feedback_vote"] for line in lines] == [None, "down"]
    vote = lines[1]
    assert list(vote) == list(FIELDS)
    assert vote["request_id"] == request_id and vote["feedback_reason"] == "incomplete"
    assert vote["category"] is not None and vote["evidence_score"] is not None
    assert vote["char_count"] is None and vote["status"] is None
    for leak in ("reset button", "RESET", "factory"):
        assert leak not in raw


def test_unknown_id_is_ignored_and_does_not_inflate_the_metric(toy_model_path, manual_index):
    with TestClient(make_app(toy_model_path, manual_index)) as client:
        response = client.post("/feedback", json={"request_id": "never-issued", "vote": "up"})
        assert response.status_code == 200 and response.json() == {"status": "ignored"}
        assert votes(client, "up") == 0
        # A failed /chat (422) issues no id either.
        client.post("/chat", json={"question": "  "}, headers={"X-Request-ID": "bad-request"})
        assert client.post("/feedback", json={"request_id": "bad-request", "vote": "up"}).json() == {
            "status": "ignored"
        }
        assert votes(client, "up") == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"request_id": "abc", "vote": "maybe"},
        {"request_id": "abc", "vote": "up", "reason": "my router is broken, call me at 555-0100"},
        {"request_id": "abc", "vote": "up", "comment": "free text"},
        {"request_id": "abc", "vote": "up", "question": "How do I reset?"},
        {"request_id": "has spaces and joao@example.com", "vote": "up"},
        {"request_id": "", "vote": "up"},
        {"vote": "up"},
    ],
)
def test_invalid_payload_is_422_without_echoing_the_input(toy_model_path, manual_index, payload):
    with TestClient(make_app(toy_model_path, manual_index)) as client:
        response = client.post("/feedback", json=payload)
    assert response.status_code == 422
    assert "joao@example.com" not in response.text and "555-0100" not in response.text


def test_feedback_shares_the_chat_rate_limit(toy_model_path, manual_index):
    app = make_app(toy_model_path, manual_index, chat_rate_limit_per_minute=2, clock=lambda: 100.0)
    with TestClient(app) as client:
        request_id = ask(client)
        body = {"request_id": request_id, "vote": "up"}
        assert client.post("/feedback", json=body).status_code == 200
        limited = client.post("/feedback", json=body)
    assert limited.status_code == 429 and "Retry-After" in limited.headers


def test_feedback_without_interaction_log_still_counts(toy_model_path, manual_index, monkeypatch):
    monkeypatch.delenv("INTERACTION_LOG_PATH", raising=False)
    with TestClient(make_app(toy_model_path, manual_index)) as client:
        request_id = ask(client)
        client.post("/feedback", json={"request_id": request_id, "vote": "up"})
        assert votes(client, "up") == 1


def test_metrics_stay_open_without_a_token(toy_model_path, manual_index, monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    with TestClient(make_app(toy_model_path, manual_index)) as client:
        assert client.get("/metrics").status_code == 200


@pytest.mark.parametrize(
    "header", [None, "", "Bearer", "Bearer wrong", "Basic s3cret-token", "s3cret-token", "Bearer s3cret-token2"]
)
def test_metrics_token_rejects_missing_or_wrong_credentials(toy_model_path, manual_index, header):
    with TestClient(make_app(toy_model_path, manual_index, metrics_token="s3cret-token")) as client:
        response = client.get("/metrics", headers={"Authorization": header} if header is not None else {})
    assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "Bearer"
    assert "s3cret-token" not in response.text and "copilot_" not in response.text


def test_metrics_token_accepts_bearer_and_comes_from_the_environment(toy_model_path, manual_index, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "  env-token ")
    with TestClient(make_app(toy_model_path, manual_index)) as client:
        assert client.get("/metrics", headers={"Authorization": "Bearer env-token"}).status_code == 200
        assert client.get("/metrics", headers={"Authorization": "bearer env-token"}).status_code == 200
        assert client.get("/metrics").status_code == 401
        # Other routes are not behind the token.
        assert client.get("/health").status_code == 200
