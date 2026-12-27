#!/usr/bin/env python
"""Gera docs/model-card.md e docs/data-card.md dos artefatos versionados (offline, determinístico).

Uso: uv run python scripts/generate_model_card.py          (escreve os cards)
     uv run python scripts/generate_model_card.py --check  (sai com 1 se os cards commitados divergirem)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ml.reporting.model_card import Artifacts, render_all  # noqa: E402


def stale_cards(rendered: dict[Path, str]) -> list[Path]:
    return [p for p, text in rendered.items() if not p.exists() or p.read_bytes() != text.encode("utf-8")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="falha se os cards divergirem dos artefatos")
    args = parser.parse_args(argv)
    rendered = render_all(Artifacts.load())
    if args.check:
        stale = stale_cards(rendered)
        for path in stale:
            print(f"DIVERGENTE: {path.relative_to(ROOT)} (rode scripts/generate_model_card.py)", file=sys.stderr)
        return 1 if stale else 0
    for path, text in rendered.items():
        path.write_bytes(text.encode("utf-8"))
        print(f"escrito {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
