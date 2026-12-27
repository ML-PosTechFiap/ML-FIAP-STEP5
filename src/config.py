"""Project paths and settings shared by training, API and (later) RAG and monitoring.

Every path is absolute, resolved from the repository root, so commands work from any working directory.
Settings that change between environments can be overridden with environment variables.
"""

import logging
import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# Local secrets and settings (.env, never in git; see .env.example). Real environment variables win.
load_dotenv(ROOT / ".env", override=False)


def non_negative_int_env(name: str, default: int) -> int:
    """Reads an integer >= 0 from the environment; fails at startup with a clear message instead of a bare ValueError.
    A negative value is a mistake too, not a silent "off"."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} inválido: {raw!r}. Use um número inteiro maior ou igual a 0.") from None
    if value < 0:
        raise ValueError(f"{name} inválido: {raw!r}. Use um número inteiro maior ou igual a 0.")
    return value


DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_TRAINED = ROOT / "models" / "trained"
MLFLOW_DIR = ROOT / "artifacts" / "mlflow"

# Dataset (see docs/dataset.md): public Hugging Face dataset, CC BY-NC 4.0, downloaded without login.
DATASET_REPO = "Tobi-Bueck/customer-support-tickets"
DATASET_FILE = "dataset-tickets-multi-lang-4-20k.csv"
RAW_CSV = DATA_RAW / DATASET_FILE
PROCESSED_CSV = DATA_PROCESSED / "tickets_en.csv"
LANGUAGE = "en"
TARGET = "queue"

SEED = 42
TEST_SIZE = 0.2
MAX_TICKET_CHARS = 1000

# MLflow: local SQLite backend + artifacts on disk, both under artifacts/mlflow.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")
MLFLOW_ARTIFACT_ROOT = (MLFLOW_DIR / "artifacts").as_uri()
MLFLOW_EXPERIMENT = "support-ticket-triage"
REGISTERED_MODEL = "support-ticket-triage"

# Model served by the API: the best pipeline of the last training, exported here by the training script.
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_TRAINED / "triage_model.joblib"))
MODEL_METADATA_PATH = MODEL_PATH.with_suffix(".json")

# --- Stage 2: RAG over the PDF manuals (/chat) ---------------------------------------------------------------------
MANUALS_DIR = Path(os.getenv("MANUALS_DIR", ROOT / "manuals"))
VECTORSTORE_DIR = ROOT / "models" / "vectorstore"
# Local embeddings: the manual never leaves the machine to be embedded (no API cost, no third party).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Chunking chosen with the first retrieval evaluation (21 questions, hit@4 1.000 at 800/150). Re-evaluated with
# 65 questions (src/rag/evaluation.py, MLflow experiment "rag-eval"; table in the README): 800/150 → hit@4 0.969,
# MRR 0.805; 1200/150 → 0.985 / 0.822. No hit@4 interval excludes zero (paired bootstrap, `python -m src.rag.evaluation
# --bootstrap`): no evidence of a difference with these 65 questions, not proof of equivalence. It stays 800/150.
# 800 characters ≈ 160–200 tokens keeps one manual section (a procedure or a table) per chunk; the 150 overlap
# keeps steps that cross a boundary together. For this manual every page is below 210 tokens, so 1200 would be
# one chunk per page without truncation (the 256-token window of all-MiniLM-L6-v2 is not reached).
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("RAG_TOP_K", "4"))
# MMR diversification of the retrieved chunks (src/rag/retrieval/mmr.py). Off unless RAG_MMR_LAMBDA is set to a
# number in [0, 1] (1 = relevance only, lower = more diversity); RAG_MMR_FETCH_K candidates are re-selected into TOP_K.
MMR_LAMBDA: float | None = float(os.environ["RAG_MMR_LAMBDA"]) if os.getenv("RAG_MMR_LAMBDA", "").strip() else None
MMR_FETCH_K = int(os.getenv("RAG_MMR_FETCH_K", "12"))
# Evidence score below which the question is out of the manual's scope (no LLM call). The score is that of the best
# sentence among the retrieved excerpts: its cosine to the question plus 0.25 × the share of the question's words it
# contains (src/rag/evidence.py), plus 0.30 if it has an identifier named in the question. It replaced the cosine of
# whole chunks, whose 0.30 threshold refused 10.8% of the in-scope questions of the 65-question set. On the 65 + 20
# questions, 0.45 refuses 3.1% of the in-scope ones and 90% of the unrelated ones; 0.50 would refuse 7.7% and 95%
# (README, "Avaliação do retrieval", `--diagnostics`). The unrelated set is small: this is a trade-off, not a margin.
DEPRECATED_THRESHOLD_VARIABLE = "RAG_RELEVANCE_THRESHOLD"


def evidence_threshold(environ: Mapping[str, str] = os.environ) -> float:
    """RAG_EVIDENCE_THRESHOLD (default 0.45). The old RAG_RELEVANCE_THRESHOLD was a chunk cosine (default 0.30) and
    means something else now, so its value is ignored, with a warning, instead of being applied to the new score."""
    if DEPRECATED_THRESHOLD_VARIABLE in environ:
        logging.getLogger("support_copilot.config").warning(
            "%s is deprecated and ignored: it was the cosine of a whole chunk (default 0.30), and the guardrail now "
            "uses the evidence score of the best sentence. Set RAG_EVIDENCE_THRESHOLD (default 0.45) instead.",
            DEPRECATED_THRESHOLD_VARIABLE,
        )
    return float(environ.get("RAG_EVIDENCE_THRESHOLD", "0.45"))


EVIDENCE_THRESHOLD = evidence_threshold()

# LLM: provider and model by environment variable; keys only from the environment (.env, never in git).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
DEFAULT_LLM_MODELS = {"gemini": "gemini-2.5-flash", "openai": "gpt-4o-mini", "offline": "extractive-demo"}

# Queues handled by the technical RAG; the others are routed to their team without calling the LLM.
TECHNICAL_QUEUES = frozenset({"Technical Support", "IT Support", "Product Support", "Service Outages and Maintenance"})

# Rate limit of POST /chat in memory, per client IP (extra layer for local use; in production the AWS WAF is the
# main control and this counter is not shared between replicas). 0 turns it off.
CHAT_RATE_LIMIT_PER_MINUTE = non_negative_int_env("CHAT_RATE_LIMIT_PER_MINUTE", 30)
# Trusted proxies in front of the API (ALB = 1). 0, the default, ignores X-Forwarded-For and uses the socket address.
CHAT_RATE_LIMIT_TRUSTED_PROXY_HOPS = non_negative_int_env("CHAT_RATE_LIMIT_TRUSTED_PROXY_HOPS", 0)
