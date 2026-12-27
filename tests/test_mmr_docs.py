"""Mantém docs/mmr-retrieval.md e o README coerentes com a configuração real do MMR."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.fixture
def clean_config(monkeypatch: pytest.MonkeyPatch):
    from src import config

    monkeypatch.delenv("RAG_MMR_LAMBDA", raising=False)
    monkeypatch.delenv("RAG_MMR_FETCH_K", raising=False)
    importlib.reload(config)
    yield config
    monkeypatch.undo()
    importlib.reload(config)


def _table_row(doc: str, var: str) -> list[str]:
    for line in doc.splitlines():
        if line.startswith(f"| `{var}`"):
            return [c.strip() for c in line.strip("|").split("|")]
    raise AssertionError(f"linha da tabela de {var} ausente em docs/mmr-retrieval.md")


def test_doc_default_fetch_k_matches_config(clean_config) -> None:
    row = _table_row(_read("docs/mmr-retrieval.md"), "RAG_MMR_FETCH_K")
    assert int(row[1]) == clean_config.MMR_FETCH_K


def test_doc_lambda_row_says_off_and_config_is_off(clean_config) -> None:
    row = _table_row(_read("docs/mmr-retrieval.md"), "RAG_MMR_LAMBDA")
    assert "desligado" in row[1]
    assert clean_config.MMR_LAMBDA is None


def test_readme_points_to_mmr_doc_and_command() -> None:
    readme = _read("README.md")
    assert "docs/mmr-retrieval.md" in readme
    assert "src.rag.mmr_eval" in readme
    assert "RAG_MMR_LAMBDA" in readme


def test_documented_flag_exists_and_example_lambda_is_consistent() -> None:
    assert '"--lambdas"' in _read("src/rag/mmr_eval.py")
    readme, doc = _read("README.md"), _read("docs/mmr-retrieval.md")
    assert "--lambdas" in readme
    assert re.search(r"ex\.: 0\.7", readme)
    assert "λ=0.7" in doc
