"""Regression gate for the offline retrieval eval: Recall@k, MRR and nDCG@k must not fall below a committed baseline.

Check:  uv run pytest tests/test_retrieval_gate.py
Update: uv run python -m src.rag.retrieval_gate --update   (after an intended change; commit the JSON with the reason)
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from src.rag import retrieval_eval as re_

BASELINE_FILE = Path(__file__).resolve().parents[2] / "data" / "eval" / "retrieval_baseline.json"
GATED_METRICS = ("recall", "mrr", "ndcg")
TOLERANCE = 0.01  # absolute drop allowed; the eval is deterministic, so this only absorbs float noise


def measure(k: int = 4) -> dict:
    """Mean Recall@k, MRR and nDCG@k per system on the fixed, leakage-free TEST set."""
    with tempfile.TemporaryDirectory() as tmp:
        report = re_.run(re_.build_demo_index(Path(tmp)), k)
    return {
        "k": k,
        "test_questions": report["split"]["test_after"],
        "tolerance": TOLERANCE,
        "systems": {s: {m: report["systems"][s][m]["mean"] for m in GATED_METRICS} for s in re_.SYSTEMS},
    }


def regressions(baseline: dict, fresh: dict) -> list[str]:
    """Human-readable failures: metrics that dropped more than the tolerance below the baseline (gains never fail)."""
    tol = baseline.get("tolerance", TOLERANCE)
    failures = []
    for system, metrics in baseline["systems"].items():
        for metric, floor in metrics.items():
            now = fresh["systems"][system][metric]
            if now < floor - tol:
                failures.append(f"{system}.{metric}@{baseline['k']}: {now:.4f} < baseline {floor:.4f} - {tol}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help=f"rewrite {BASELINE_FILE.name} with the current numbers")
    args = parser.parse_args()
    current = json.loads(BASELINE_FILE.read_text(encoding="utf-8")) if BASELINE_FILE.exists() else {"k": 4}
    fresh = measure(current["k"])
    if args.update:
        BASELINE_FILE.write_text(json.dumps(fresh, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline updated: {BASELINE_FILE}")
        return
    failures = regressions(current, fresh)
    print("\n".join(failures) or "no regression")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
