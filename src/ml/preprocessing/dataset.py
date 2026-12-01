"""From the raw CSV to the training table: one text column and the target category."""

import pandas as pd

from src.config import LANGUAGE, PROCESSED_CSV, RAW_CSV, TARGET
from src.ml.preprocessing.text import clean_text, ticket_text

MIN_CLEAN_CHARS = 10


def build_dataset(raw: pd.DataFrame, language: str = LANGUAGE) -> pd.DataFrame:
    """Keeps one language, joins subject + body, cleans it and drops empty, too short and duplicated tickets."""
    frame = raw[raw["language"] == language].copy()
    frame = frame.dropna(subset=[TARGET])
    frame["text"] = [ticket_text(s, b) for s, b in zip(frame["subject"], frame["body"], strict=True)]
    frame["clean_text"] = frame["text"].map(clean_text)
    frame = frame[frame["clean_text"].str.len() >= MIN_CLEAN_CHARS]
    frame = frame.drop_duplicates(subset=["clean_text"])
    return frame[["text", "clean_text", TARGET]].rename(columns={TARGET: "label"}).reset_index(drop=True)


def load_processed(refresh: bool = False) -> pd.DataFrame:
    """Loads data/processed, building it from data/raw the first time (or when refresh=True)."""
    if PROCESSED_CSV.exists() and not refresh:
        return pd.read_csv(PROCESSED_CSV)
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} não encontrado. Rode: uv run python scripts/download_data.py")
    frame = build_dataset(pd.read_csv(RAW_CSV))
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED_CSV, index=False)
    return frame
