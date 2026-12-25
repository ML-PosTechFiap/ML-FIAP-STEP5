"""Offline persistence, independent workers and production startup policy."""

from concurrent.futures import ProcessPoolExecutor

import pytest

from api.main import create_app
from src.observability.feedback import PersistentInteractions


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
