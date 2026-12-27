"""Mantém docs/mmr-retrieval.md e o README coerentes com a configuração real do MMR."""

from __future__ import annotations

import re
from pathlib import Path

from src import config

ROOT = Path(__file__).resolve().parent.parent
DOC = (ROOT / "docs" / "mmr-retrieval.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_doc_default_fetch_k_matches_config() -> None:
    match = re.search(r"`RAG_MMR_FETCH_K`\s*\|\s*(\d+)", DOC)
    assert match, "docs/mmr-retrieval.md deve listar o padrão de RAG_MMR_FETCH_K"
    assert int(match.group(1)) == config.MMR_FETCH_K


def test_mmr_is_off_by_default_as_documented() -> None:
    assert "desligado" in DOC
    assert config.MMR_LAMBDA is None


def test_readme_points_to_mmr_doc_and_command() -> None:
    assert "docs/mmr-retrieval.md" in README
    assert "src.rag.mmr_eval" in README
    assert "RAG_MMR_LAMBDA" in README
