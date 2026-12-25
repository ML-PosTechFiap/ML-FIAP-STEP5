"""Verifica que os links relativos em docs/entrega-pos.md apontam para arquivos existentes."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = ROOT / "docs" / "entrega-pos.md"
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def test_entrega_pos_links_exist() -> None:
    content = DOC_PATH.read_text(encoding="utf-8")
    links = LINK_RE.findall(content)
    assert links, "Esperado ao menos um link markdown em docs/entrega-pos.md"

    missing: list[str] = []
    for raw_target in links:
        if raw_target.startswith(("http://", "https://", "#")):
            continue
        target_path = (DOC_PATH.parent / raw_target).resolve()
        if not target_path.exists():
            missing.append(raw_target)

    assert not missing, f"Links quebrados em docs/entrega-pos.md: {missing}"
