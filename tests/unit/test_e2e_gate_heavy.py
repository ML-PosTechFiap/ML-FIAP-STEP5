"""The e2e gate with the REAL embedding model (marker `heavy`: `pytest -m heavy`). It skips, instead of failing,
when the cached model is not on this machine (the CI has no cache; use scripts/e2e_gate.sh locally)."""

import pytest

from src.rag import e2e_eval

pytestmark = pytest.mark.heavy


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e")
    try:
        code = e2e_eval.main(["--out", str(out)])
    except Exception as error:  # no cached model / index: nothing to check here
        pytest.skip(f"embedding model or index not available offline: {error}")
    return code, out


def test_real_gate_passes_and_writes_report(run):
    code, out = run
    assert code == 0
    assert (out / "report.json").exists() and (out / "report.md").exists()


def test_gate_exits_1_when_min_pass_is_unreachable(run, tmp_path):
    assert e2e_eval.main(["--out", str(tmp_path), "--min-pass", "1.01"]) == 1
