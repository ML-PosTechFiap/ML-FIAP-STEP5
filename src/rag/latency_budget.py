"""Per-stage latency budget of /chat, measured with a deterministic fake clock (no real time, offline).

Usage: uv run python -m src.rag.latency_budget [--check]   (budget: data/eval/latency_budget.json)

The real service times its stages with time.perf_counter (src/rag/service.py). Here that clock is replaced by a
logical one: every component that does work (triage, query embedding, generation) advances it by a fixed cost, and
every clock read advances it by one tick. The numbers are therefore reproducible and say nothing about the speed of
a real machine: the budget protects the SHAPE of the pipeline (a stage that starts doing more work, or a new stage
nobody budgeted), not wall-clock performance. Measure real latency separately (docs/observabilidade.md).
Retrieval includes the rerank/MMR step: the service has no separate stage for it.
Dev tool: it builds the demo manual with scripts.generate_manual; do not run it from a built image.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, ROOT
from src.ml.prediction.predictor import Prediction

BUDGET_FILE = ROOT / "data" / "eval" / "latency_budget.json"
STAGES = ("input_guard", "triage", "retrieval", "generation", "output_guard")
TICK = 0.0001  # seconds added by every clock read
TRIAGE_COST = 0.004
EMBED_QUERY_COST = 0.006
GENERATION_BASE = 0.008
GENERATION_PER_CHAR = 0.000002


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def perf_counter(self) -> float:
        self.now += TICK
        return self.now


class _ClockedEmbeddings(Embeddings):
    """Hashed bag of words (deterministic) whose query embedding costs EMBED_QUERY_COST of fake time."""

    def __init__(self, clock: FakeClock, dimensions: int = 512):
        import re
        import zlib

        self.clock, self.dimensions, self._re, self._crc = clock, dimensions, re, zlib

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in self._re.findall(r"[a-z0-9]{3,}", text.lower()):
            vector[self._crc.crc32(word.encode()) % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.clock.advance(EMBED_QUERY_COST)
        return self._embed(text)


class _ClockedPredictor:
    metadata = {"model_name": "fake"}

    def __init__(self, clock: FakeClock):
        self.clock = clock

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        self.clock.advance(TRIAGE_COST)
        return Prediction("Technical Support", 0.8, [])


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


@dataclass
class Measurement:
    stages: dict[str, dict[str, float]] = field(default_factory=dict)
    requests: int = 0


def measure(questions: list[str], index_directory: Path) -> Measurement:
    """Runs every question through the real SupportChatService with fake clock, embeddings and triage."""
    import src.rag.service as service_module
    from scripts.generate_manual import build
    from src.rag.generation.llm import llm_from_env
    from src.rag.retrieval.vectorstore import ManualIndex

    clock = FakeClock()
    build(index_directory / "orbitlink-ax3000-user-manual.pdf")
    index = ManualIndex.from_folder(
        index_directory, _ClockedEmbeddings(clock), CHUNK_SIZE, CHUNK_OVERLAP, mmr_lambda=None
    )
    offline = llm_from_env("offline")

    def generate(value):
        clock.advance(GENERATION_BASE + GENERATION_PER_CHAR * len(str(value)))
        return offline.invoke(value)

    technical = frozenset({"Technical Support"})
    service = service_module.SupportChatService(index, RunnableLambda(generate), technical, 4, 0.45)
    original = service_module.time
    service_module.time = SimpleNamespace(perf_counter=clock.perf_counter)
    samples: dict[str, list[float]] = {}
    try:
        for question in questions:
            outcome = service.answer(question, _ClockedPredictor(clock))
            for name, seconds in outcome.timings.items():
                samples.setdefault(name, []).append(seconds * 1000)
    finally:
        service_module.time = original
    return Measurement(
        {
            name: {"p50": round(percentile(v, 50), 3), "p95": round(percentile(v, 95), 3), "n": len(v)}
            for name, v in sorted(samples.items())
        },
        len(questions),
    )


def load_budget(path: Path = BUDGET_FILE) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding="utf-8"))["stages_ms"]


def check(measurement: Measurement, budget: dict[str, dict[str, float]]) -> list[str]:
    """Violations, each naming its stage: a stage over its p50/p95 budget, or a measured stage with no budget."""
    problems = []
    for name, observed in measurement.stages.items():
        if name not in budget:
            problems.append(f"etapa '{name}' sem orçamento em data/eval/latency_budget.json")
            continue
        for key in ("p50", "p95"):
            if observed[key] > budget[name][key]:
                problems.append(f"etapa '{name}' estourou {key}: {observed[key]} ms > orçamento {budget[name][key]} ms")
    return problems


def default_questions() -> list[str]:
    from src.rag.evaluation import EVAL_QUESTIONS, NEAR_DOMAIN_QUESTIONS, OUT_OF_SCOPE_QUESTIONS

    return [q for q, _ in EVAL_QUESTIONS] + list(OUT_OF_SCOPE_QUESTIONS) + list(NEAR_DOMAIN_QUESTIONS)


def run() -> Measurement:
    with tempfile.TemporaryDirectory() as tmp:
        return measure(default_questions(), Path(tmp))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 1 if a stage exceeds its budget")
    args = parser.parse_args()
    measurement = run()
    print(json.dumps({"requests": measurement.requests, "stages_ms": measurement.stages}, indent=2))
    problems = check(measurement, load_budget()) if args.check else []
    for problem in problems:
        print("FALHA:", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
