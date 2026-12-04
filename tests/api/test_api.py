from fastapi.testclient import TestClient

from api.main import create_app
from api.routes.triage import triage as triage_endpoint
from api.schemas.triage import TicketRequest
from tests.fakes import StubPredictor


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_name"] == "toy_logreg" and body["model_version"] == 7
    assert body["rag_ready"] is False and body["llm_configured"] is False
    assert "X-Request-ID" in response.headers


def test_triage_returns_category_and_confidence(client):
    response = client.post("/triage", json={"text": "The server crashed after the update and keeps failing"})
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "Technical Support"
    assert 0 < body["confidence"] <= 1
    assert body["model_name"] == "toy_logreg" and body["model_version"] == 7
    assert all({"category", "probability"} <= set(item) for item in body["alternatives"])


def test_triage_masks_obfuscated_pii_before_classifier():
    predictor = StubPredictor("Technical Support")
    triage_endpoint(TicketRequest(text="CPF 123 456 789 09 ana[at]example[dot]com"), predictor)
    assert "123 456 789 09" not in predictor.texts[0]
    assert "ana@example.com" not in predictor.texts[0]


def test_empty_text_returns_422_with_clear_message(client):
    response = client.post("/triage", json={"text": "   "})
    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["loc"] == ["body", "text"]
    assert "o campo não pode ficar vazio" in detail["msg"]


def test_text_over_1000_chars_returns_422_without_echoing_it(client):
    text = "my card number is 4111 " + "x" * 1000
    response = client.post("/triage", json={"text": text})
    assert response.status_code == 422
    assert "o máximo é 1000" in response.json()["detail"][0]["msg"]
    assert "4111" not in response.text  # the ticket is not echoed back (LGPD)


def test_missing_text_returns_422(client):
    assert client.post("/triage", json={}).status_code == 422


def test_without_model_health_is_degraded_and_triage_is_503(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib", chat_service_factory=None)) as client:
        assert client.get("/health").json()["status"] == "degraded"
        assert client.post("/triage", json={"text": "hello"}).status_code == 503
