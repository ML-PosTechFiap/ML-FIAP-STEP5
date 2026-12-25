"""Offline persistence, independent workers and production startup policy."""

from concurrent.futures import ProcessPoolExecutor

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.observability.feedback import PersistentInteractions
from tests.api.test_feedback import ask, make_app


def claim_from_worker(path):
    return PersistentInteractions(path).claim("synthetic", "up", None)[0]


def test_feedback_restart_and_concurrent_workers(tmp_path):
    path = tmp_path / "feedback.sqlite3"
    PersistentInteractions(path).remember("synthetic", "network", 0.5, 0.8)
    with ProcessPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(claim_from_worker, [path] * 8))
    assert results.count("recorded") == 1
    assert results.count("duplicate") == 7
    restarted = PersistentInteractions(path)
    restarted.remember("synthetic", "different", 1, 1)
    result, entry = restarted.claim("synthetic")
    assert result == "duplicate" and entry.category == "network"
    assert restarted.claim("unknown") == ("ignored", None)


def test_persistent_index_retention(tmp_path):
    store = PersistentInteractions(tmp_path / "feedback.sqlite3", max_items=2)
    for key in ("a", "b", "c"):
        store.remember(key, None, None, None)
    assert len(store) == 2
    assert store.claim("a") == ("ignored", None)


def test_production_requires_metrics_token(monkeypatch, tmp_path):
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "feedback.sqlite3"))
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    with pytest.raises(ValueError, match="METRICS_TOKEN"):
        create_app(chat_service_factory=None)
    monkeypatch.setenv("METRICS_TOKEN", "offline-test-token")
    assert create_app(chat_service_factory=None).state.metrics_token == "offline-test-token"


def submit_from_api_worker(args):
    path, request_id = args
    with TestClient(create_app(model_path=path.parent / "missing.joblib", chat_service_factory=None)) as client:
        return client.post("/feedback", json={"request_id": request_id, "vote": "up"}).json()["status"]


def test_chat_id_survives_api_restart_and_vote_on_other_processes(toy_model_path, manual_index, tmp_path):
    with TestClient(make_app(toy_model_path, manual_index)) as client:
        request_id = ask(client)
    path = tmp_path / "feedback.sqlite3"
    with ProcessPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(submit_from_api_worker, [(path, request_id)] * 6))
    assert results.count("recorded") == 1 and results.count("duplicate") == 5
    with TestClient(make_app(toy_model_path, manual_index)) as restarted:
        body = {"request_id": request_id, "vote": "down", "reason": "incorrect"}
        assert restarted.post("/feedback", json=body).json() == {"status": "duplicate"}
    import sqlite3

    db = sqlite3.connect(path)
    try:
        row = db.execute("SELECT category,best_score,evidence_score,voted,vote,reason FROM feedback").fetchone()
        assert row[0] is not None and row[1] is not None and row[2] is not None
        assert row[3:] == (1, "up", None)
    finally:
        db.close()
    raw = path.read_bytes()
    assert b"reset button" not in raw and b"RESET" not in raw


@pytest.mark.parametrize("app_env", [None, "", "staging", "prod", "unknown"])
def test_metrics_fail_closed_without_explicit_development(monkeypatch, app_env):
    if app_env is None:
        monkeypatch.delenv("APP_ENV", raising=False)
    else:
        monkeypatch.setenv("APP_ENV", app_env)
    with TestClient(create_app(chat_service_factory=None)) as client:
        response = client.get("/metrics")
        assert response.status_code == 503 and "copilot_" not in response.text
        assert client.get("/health").status_code == 200


@pytest.mark.parametrize("app_env", [None, "staging", "production"])
def test_metrics_require_bearer_in_public_environments(monkeypatch, app_env):
    if app_env is None:
        monkeypatch.delenv("APP_ENV", raising=False)
    else:
        monkeypatch.setenv("APP_ENV", app_env)
    app = create_app(chat_service_factory=None, metrics_token="offline-test-token")
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer offline-test-token"}).status_code == 200


@pytest.mark.parametrize("token", ["", "   "])
def test_production_rejects_empty_explicit_metrics_token(monkeypatch, token):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("METRICS_TOKEN", "must-not-override-explicit-empty")
    with pytest.raises(ValueError, match="METRICS_TOKEN"):
        create_app(chat_service_factory=None, metrics_token=token)
