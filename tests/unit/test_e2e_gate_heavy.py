"""The e2e gate with the REAL embedding model (marker `heavy`: `pytest -m heavy`). It skips only when the cached
model is missing (the CI has no cache; use scripts/e2e_gate.sh locally); any other error fails the test."""

import pytest
from huggingface_hub import try_to_load_from_cache

from src.config import EMBEDDING_MODEL
from src.rag import e2e_eval

pytestmark = [
    pytest.mark.heavy,
    pytest.mark.skipif(
        not isinstance(try_to_load_from_cache(EMBEDDING_MODEL, "config.json"), str),
        reason=f"embedding model {EMBEDDING_MODEL} is not cached on this machine",
    ),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e")
    return e2e_eval.main(["--out", str(out)]), out


def test_real_gate_passes_and_writes_report(run):
    code, out = run
    assert code == 0
    assert (out / "report.json").exists() and (out / "report.md").exists()


def test_gate_exits_1_when_min_pass_is_unreachable(run, tmp_path):
    assert e2e_eval.main(["--out", str(tmp_path), "--min-pass", "1.01"]) == 1
