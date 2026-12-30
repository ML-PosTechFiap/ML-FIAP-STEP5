"""Prepares everything the API needs, from a clean clone: dataset → trained model (MLflow) → manual → FAISS index,
plus the embedding model in the Hugging Face cache. Used by the Dockerfile (build time) and handy locally.

Usage: uv run python scripts/prepare_artifacts.py [--force]
Steps already done are skipped unless --force. Needs network (dataset and embedding model downloads).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    MANUALS_DIR,
    MODEL_PATH,
    RAW_CSV,
    VECTORSTORE_DIR,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="refaz todas as etapas")
    args = parser.parse_args()

    if args.force or not RAW_CSV.exists():
        from scripts.download_data import main as download

        download()
    if args.force or not MODEL_PATH.exists():
        from src.ml.training.train import train

        train()
    if args.force or not list(MANUALS_DIR.glob("*.pdf")):
        from scripts.generate_manual import build

        print(f"Manual gerado em {build()}")

    from src.rag.ingestion.pipeline import run_ingestion_pipeline
    from src.rag.retrieval.vectorstore import local_embeddings

    result = run_ingestion_pipeline(
        MANUALS_DIR,
        local_embeddings(EMBEDDING_MODEL),
        cache_dir=VECTORSTORE_DIR,
        model_name=EMBEDDING_MODEL,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        force=args.force,
    )
    status = "skip idempotente (manifesto inalterado)" if result.skipped else "reconstruído atomicamente"
    manifest_hash = result.manifest.manifest_hash if result.manifest else result.index.fingerprint
    print(
        f"Índice FAISS ({status}): {result.index.chunk_count} trechos em {VECTORSTORE_DIR} "
        f"(embeddings {EMBEDDING_MODEL}, manifesto {manifest_hash})"
    )


if __name__ == "__main__":
    main()
