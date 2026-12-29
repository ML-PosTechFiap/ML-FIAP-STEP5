"""Regression gate for the offline retrieval eval: Recall@k, MRR and nDCG@k must not fall below the committed baseline.

The baseline is the committed report `docs/retrieval-eval.json` (single source of truth, also checked for equality by
`tests/test_retrieval_eval.py`). This gate adds a one-sided check with a tolerance, for every system.

Check:  uv run pytest tests/test_retrieval_gate.py
Update: uv run python -m src.rag.retrieval_gate --update [--allow-lower]   (then update docs/retrieval-eval.md numbers)
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from src.rag import retrieval_eval as re_

BASELINE_FILE = Path(__file__).resolve().parents[2] / "docs" / "retrieval-eval.json"
GATED_METRICS = ("recall", "mrr", "ndcg")
TOLERANCE = 0.01  # absolute drop allowed; the eval is deterministic, so this only absorbs float noise


def measure(k: int = 4) -> dict:
    """Full eval report on the fixed, leakage-free TEST set."""
    with tempfile.TemporaryDirectory() as tmp:
        return re_.run(re_.build_demo_index(Path(tmp)), k)


def regressions(baseline: dict, fresh: dict, tolerance: float = TOLERANCE) -> list[str]:
    """Failures: structural drift (systems, question count) and drops beyond the tolerance. Gains never fail."""
    failures = []
    if set(baseline["systems"]) != set(re_.SYSTEMS):
        failures.append(f"baseline systems {sorted(baseline['systems'])} != SYSTEMS {sorted(re_.SYSTEMS)}")
    if baseline["split"]["test_after"] != fresh["split"]["test_after"]:
        failures.append(f"test questions changed: {baseline['split']['test_after']} -> {fresh['split']['test_after']}")
    for system in sorted(set(baseline["systems"]) & set(fresh["systems"])):
        for metric in GATED_METRICS:
            floor = baseline["systems"][system][metric]["mean"]
            now = fresh["systems"][system][metric]["mean"]
            if now < floor - tolerance:
                failures.append(f"{system}.{metric}@{baseline['k']}: {now:.4f} < baseline {floor:.4f} - {tolerance}")
    return failures


def deltas(old: dict, new: dict) -> list[tuple[str, str, float, float]]:
    """(system, metric, old, new) for every gated metric present in both reports."""
    return [
        (s, m, old["systems"][s][m]["mean"], new["systems"][s][m]["mean"])
        for s in new["systems"]
        if s in old["systems"]
        for m in GATED_METRICS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help=f"rewrite {BASELINE_FILE.name} with the current numbers")
    parser.add_argument("--allow-lower", action="store_true", help="with --update, accept lower metrics")
    args = parser.parse_args()
    old = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    fresh = measure(old["k"])
    if not args.update:
        failures = regressions(old, fresh)
        print("\n".join(failures) or "no regression")
        raise SystemExit(1 if failures else 0)
    changes = deltas(old, fresh)
    for system, metric, before, after in changes:
        print(f"{system:16s} {metric:7s} {before:.4f} -> {after:.4f} ({after - before:+.4f})")
    lower = [c for c in changes if c[3] < c[2] - 1e-9]
    if lower and not args.allow_lower:
        print(f"refused: {len(lower)} metric(s) would go down; pass --allow-lower to accept")
        raise SystemExit(1)
    BASELINE_FILE.write_text(json.dumps(fresh, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"baseline updated: {BASELINE_FILE}")


if __name__ == "__main__":
    main()
