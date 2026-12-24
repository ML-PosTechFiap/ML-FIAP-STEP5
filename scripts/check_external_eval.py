"""Verifies the external triage evaluation set against the training data (offline, local embeddings).

Usage: uv run python scripts/check_external_eval.py
Exit code 1 when the set has fewer than 150 items, misses a queue, repeats a training text (same hash of the cleaned
text) or is too close to the training set (cosine similarity >= 0.95). Needs data/processed/tickets_en.csv
(uv run python scripts/download_data.py, then the training step) and the embedding model in the local cache.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROCESSED_CSV  # noqa: E402
from src.ml.evaluation.external_check import (  # noqa: E402
    EXTERNAL_FILE,
    SIMILARITY_LIMIT,
    check_external,
    default_embedder,
    load_items,
)
from src.ml.preprocessing.dataset import load_processed  # noqa: E402


def main() -> int:
    if not PROCESSED_CSV.exists():
        print(f"missing {PROCESSED_CSV}: prepare the training data first", file=sys.stderr)
        return 2
    report = check_external(load_items(), load_processed(), default_embedder(), file_size=EXTERNAL_FILE.stat().st_size)
    print(f"items: {report.items} | double review: {report.double_review}")
    for queue, count in sorted(report.per_queue.items()):
        print(f"  {count:3d}  {queue}")
    print(
        f"max similarity with the training set: {report.max_similarity:.3f} "
        f"(limit {SIMILARITY_LIMIT}; item {report.most_similar})"
    )
    for error in report.errors:
        print(f"ERROR: {error}")
    print("OK" if report.ok else f"FAILED: {len(report.errors)} problem(s)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
