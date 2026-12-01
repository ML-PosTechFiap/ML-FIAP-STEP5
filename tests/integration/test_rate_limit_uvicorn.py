"""Rate limit behind a real uvicorn server: TestClient skips uvicorn's proxy-header middleware, which is where a
forged X-Forwarded-For used to win a fresh bucket (uvicorn trusts 127.0.0.1 by default)."""

import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from api.main import create_app
from src.config import TECHNICAL_QUEUES
from src.rag.service import SupportChatService
from tests.fakes import RecordingChatModel

QUESTION = {"question": "How do I factory reset the router with the reset button?"}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture()
def run_server(toy_model_path, manual_index):
    servers = []

    def start(hops, proxy_headers):
        def factory():
            llm = RecordingChatModel(answers=["Hold the RESET button for 10 seconds [page 10]."] * 50)
            return SupportChatService(manual_index, llm, TECHNICAL_QUEUES, top_k=4, relevance_threshold=0.2)

        app = create_app(
            toy_model_path, chat_service_factory=factory, chat_rate_limit_per_minute=1, trusted_proxy_hops=hops
        )
        port = free_port()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="warning", access_log=False, proxy_headers=proxy_headers
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 15
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started, "uvicorn did not start"
        servers.append((server, thread))
        return f"http://127.0.0.1:{port}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)


def codes(base, forwarded):
    with httpx.Client(base_url=base, timeout=10) as client:
        return [
            client.post("/chat", json=QUESTION, headers={"X-Forwarded-For": value}).status_code for value in forwarded
        ]


def test_forged_x_forwarded_for_does_not_open_a_new_bucket(run_server):
    base = run_server(hops=0, proxy_headers=False)  # what the Dockerfile CMD does (--no-proxy-headers)
    assert codes(base, ["1.1.1.1", "2.2.2.2", "3.3.3.3", "4.4.4.4"]) == [200, 429, 429, 429]


def test_trusted_hops_use_the_proxy_observed_address(run_server):
    base = run_server(hops=1, proxy_headers=False)
    assert codes(base, ["9.9.9.9, 1.1.1.1", "9.9.9.9, 2.2.2.2", "8.8.8.8, 1.1.1.1"]) == [200, 200, 429]


def test_dockerfile_runs_uvicorn_without_proxy_headers():
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text(encoding="utf-8")
    cmd = next(line for line in dockerfile.splitlines() if line.startswith("CMD") and "uvicorn" in line)
    assert '"--no-proxy-headers"' in cmd
