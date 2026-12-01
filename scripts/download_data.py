"""Downloads the public support-ticket dataset from Hugging Face into data/raw (no login needed).

Usage: uv run python scripts/download_data.py
Source and license: docs/dataset.md (Tobi-Bueck/customer-support-tickets, CC BY-NC 4.0).
"""

import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_RAW, DATASET_FILE, DATASET_REPO, RAW_CSV  # noqa: E402


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(repo_id=DATASET_REPO, filename=DATASET_FILE, repo_type="dataset")
    shutil.copyfile(cached, RAW_CSV)
    size_mb = RAW_CSV.stat().st_size / 1_000_000
    print(f"Dataset salvo em {RAW_CSV} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
