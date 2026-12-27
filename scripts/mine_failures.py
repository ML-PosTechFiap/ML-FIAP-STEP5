"""Failure mining over the interaction/feedback JSONL: writes the review queue and the label candidates. Offline.

  uv run python scripts/mine_failures.py [--log FILE ...] [--out-queue reports/failure_queue.json]
                                         [--out-candidates data/eval/candidates.json] [--latency-budget-ms N]

Both outputs hold only masked questions + hashes (src/rag/failure_mining.py). candidates.json is never read by the
e2e gate: a person labels a candidate and copies it into e2e_scenarios.json by hand.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag.failure_mining import (  # noqa: E402
    Thresholds,
    build_candidates,
    build_queue,
    dumps,
    read_files,
    write_private,
)

DEFAULT_LOG = ROOT / "artifacts" / "monitoring" / "interactions.jsonl"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, nargs="+", default=[DEFAULT_LOG])
    parser.add_argument("--out-queue", type=Path, default=ROOT / "reports" / "failure_queue.json")
    parser.add_argument("--out-candidates", type=Path, default=ROOT / "data" / "eval" / "candidates.json")
    parser.add_argument("--latency-budget-ms", type=float, default=None)
    args = parser.parse_args(argv)

    readable = [path for path in args.log if path.is_file()]
    if not readable:
        print(f"Nenhum log encontrado em {[str(p) for p in args.log]}: nada foi escrito.", file=sys.stderr)
        return 2
    rows, skipped = read_files(readable)
    queue = build_queue(rows, skipped, Thresholds(latency_ms=args.latency_budget_ms))
    for path, data in ((args.out_queue, queue), (args.out_candidates, build_candidates(queue))):
        write_private(path, dumps(data))
    s = queue["summary"]
    print(
        f"{s['interactions']} interações, {s['flagged']} falhas em {s['groups']} grupos, "
        f"{s['lines_skipped']} linhas ignoradas"
    )
    print(f"fila: {args.out_queue}\ncandidatos: {args.out_candidates}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
