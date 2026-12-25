"""SQLite connections are closed on success and failure; persistence never falls back to memory."""

import sqlite3

import pytest

from src.observability.feedback import PersistentInteractions


def test_connections_close_and_failed_claim_rolls_back(tmp_path, monkeypatch):
    closed = []
    original_connect = sqlite3.connect

    class TrackedConnection(sqlite3.Connection):
        def close(self):
            closed.append(self)
            super().close()

    def connect(*args, **kwargs):
        return original_connect(*args, **kwargs, factory=TrackedConnection)

    monkeypatch.setattr(sqlite3, "connect", connect)
    store = PersistentInteractions(tmp_path / "feedback.sqlite3")
    store.remember("first", "network", 0.5, 0.8)
    assert len(store) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        store.claim("first", object())  # unsupported SQL parameter; no partial vote may survive
    assert store.claim("first", "up")[0] == "recorded"
    assert store.claim("first", "down")[0] == "duplicate"
    assert len(closed) == 6
    for db in closed:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")


@pytest.mark.parametrize("path", ["", "  ", ":memory:"])
def test_feedback_requires_a_durable_path(path):
    with pytest.raises(ValueError, match="persistent"):
        PersistentInteractions(path)


def test_storage_error_does_not_fall_back_to_memory(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        PersistentInteractions(tmp_path)  # a directory cannot be a database


def test_retention_requires_positive_capacity(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        PersistentInteractions(tmp_path / "feedback.sqlite3", max_items=0)
