"""Independent calibration of the RAG relevance (evidence) threshold, offline.

Usage: uv run python -m src.rag.threshold_calibration [--set data/eval/threshold_calibration.json] [--details]

The question set (data/eval/threshold_calibration.json, documented in docs/rag-threshold-calibration.md) has two
splits. The threshold is chosen on "dev" only; "test" is reported once, never used to choose. The production default
changes only if the held-out paired bootstrap interval of (chosen - production) balanced accuracy excludes zero.

Definitions (a question is "answered" when the guardrail does not refuse it: evidence >= threshold and no foreign
product; raw scores are compared, rounding happens only when printing):
  answer recall      answerable questions that are answered
  abstain recall     unanswerable questions that are refused
  answer precision   answered questions that are answerable AND have the expected page in the top-k
  abstain precision  refused questions that are unanswerable
  balanced accuracy  mean of answer recall and abstain recall (the selection criterion)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EVIDENCE_THRESHOLD, TOP_K

DEFAULT_SET = Path(__file__).resolve().parents[2] / "data" / "eval" / "threshold_calibration.json"
THRESHOLD_GRID = tuple(round(0.30 + 0.05 * step, 2) for step in range(7))  # 0.30 ... 0.60
SPLITS = ("dev", "test")
LABELS = ("answerable", "unanswerable")
RESAMPLES = 5000
SEED = 42
CONFIDENCE = 0.95
METRICS = ("answer_recall", "abstain_recall", "answer_precision", "abstain_precision", "balanced_accuracy")


@dataclass(frozen=True)
class CalibrationQuestion:
    question: str
    label: str
    expected_page: int | None
    split: str
    kind: str


def load_calibration_set(path: Path = DEFAULT_SET) -> list[CalibrationQuestion]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("The calibration file must hold a non-empty 'items' list.")
    questions = []
    for index, item in enumerate(items):
        where = f"item {index}"
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"{where}: 'question' must be a non-empty string.")
        if item.get("label") not in LABELS:
            raise ValueError(f"{where}: 'label' must be one of {LABELS}.")
        if item.get("split") not in SPLITS:
            raise ValueError(f"{where}: 'split' must be one of {SPLITS}.")
        page = item.get("expected_page")
        if item["label"] == "answerable" and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
            raise ValueError(f"{where}: an answerable question needs a positive integer 'expected_page'.")
        if item["label"] == "unanswerable" and page is not None:
            raise ValueError(f"{where}: an unanswerable question must have 'expected_page' null.")
        questions.append(
            CalibrationQuestion(item["question"], item["label"], page, item["split"], str(item.get("kind", "")))
        )
    return questions


def score_questions(service, questions: list[CalibrationQuestion]) -> pd.DataFrame:
    """Threshold-independent facts per question: the best evidence score, whether a foreign product is named, and
    the rank of the expected page in the top-k. The threshold is applied later by `outcomes`."""
    from src.guardrails.scope import find_foreign_product

    rows = []
    for item in questions:
        hits = service.index.search(item.question, k=service.top_k)
        pages = [hit.page for hit in hits]
        rank = pages.index(item.expected_page) + 1 if item.expected_page in pages else None
        foreign = bool(service.product_scope and find_foreign_product(item.question, service.index.vocabulary))
        rows.append(
            {
                "question": item.question,
                "label": item.label,
                "split": item.split,
                "kind": item.kind,
                "expected_page": item.expected_page,
                "rank": rank,
                "relevance": max(hit.relevance for hit in hits),
                "foreign_product": foreign,
            }
        )
    return pd.DataFrame(rows)


def outcomes(frame: pd.DataFrame, threshold: float) -> dict[str, np.ndarray]:
    """Per-question 0/1 vectors at one threshold. Raw scores, never rounded."""
    answerable = (frame["label"] == "answerable").to_numpy()
    refused = (frame["relevance"].to_numpy(dtype=float) < threshold) | frame["foreign_product"].to_numpy(dtype=bool)
    page_hit = frame["rank"].notna().to_numpy()
    return {
        "answerable": answerable,
        "answered": ~refused,
        "refused": refused,
        "good_answer": ~refused & answerable & page_hit,
    }


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def metrics_at(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    o = outcomes(frame, threshold)
    return _metrics_from_vectors(o["answerable"], o["answered"], o["good_answer"])


def _metrics_from_vectors(answerable, answered, good_answer) -> dict[str, float]:
    unanswerable = ~answerable
    answer_recall = _ratio((answered & answerable).sum(), answerable.sum())
    abstain_recall = _ratio((~answered & unanswerable).sum(), unanswerable.sum())
    return {
        "answer_recall": answer_recall,
        "abstain_recall": abstain_recall,
        "answer_precision": _ratio(good_answer.sum(), answered.sum()),
        "abstain_precision": _ratio((~answered & unanswerable).sum(), (~answered).sum()),
        "balanced_accuracy": (answer_recall + abstain_recall) / 2,
    }


def retrieval_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """hit@1, hit@k and MRR over the answerable questions (they do not depend on the threshold)."""
    ranks = frame[frame["label"] == "answerable"]["rank"]
    if ranks.empty:
        return {"hit_at_1": float("nan"), "hit_at_k": float("nan"), "mrr": float("nan")}
    return {
        "hit_at_1": float((ranks == 1).mean()),
        "hit_at_k": float(ranks.notna().mean()),
        "mrr": float(ranks.map(lambda rank: 1 / rank if pd.notna(rank) else 0.0).mean()),
    }


def bootstrap_metrics(
    frame: pd.DataFrame,
    threshold: float,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
) -> dict[str, tuple[float, float, float]]:
    """Point estimate and percentile CI of every metric, resampling questions with replacement (fixed seed).
    Resamples where a ratio is undefined (no answered / no refused question) are skipped for that metric."""
    if frame.empty:
        raise ValueError("frame must not be empty")
    o = outcomes(frame, threshold)
    point = _metrics_from_vectors(o["answerable"], o["answered"], o["good_answer"])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(frame), size=(resamples, len(frame)))
    answerable, answered, good = (o[key][picks] for key in ("answerable", "answered", "good_answer"))
    unanswerable = ~answerable
    with np.errstate(invalid="ignore", divide="ignore"):
        answer_recall = (answered & answerable).sum(1) / answerable.sum(1)
        abstain_recall = (~answered & unanswerable).sum(1) / unanswerable.sum(1)
        samples = {
            "answer_recall": answer_recall,
            "abstain_recall": abstain_recall,
            "answer_precision": good.sum(1) / answered.sum(1),
            "abstain_precision": (~answered & unanswerable).sum(1) / (~answered).sum(1),
            "balanced_accuracy": (answer_recall + abstain_recall) / 2,
        }
    tail = (1 - confidence) / 2 * 100
    result = {}
    for name in METRICS:
        values = samples[name][np.isfinite(samples[name])]
        low, high = np.percentile(values, [tail, 100 - tail]) if values.size else (float("nan"), float("nan"))
        result[name] = (point[name], float(low), float(high))
    return result


@dataclass(frozen=True)
class PairedDiff:
    mean: float
    low: float
    high: float


def paired_balanced_accuracy_diff(
    frame: pd.DataFrame,
    candidate: float,
    baseline: float,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
) -> PairedDiff:
    """Paired bootstrap of balanced accuracy (candidate - baseline) over the same resampled questions."""
    if frame.empty:
        raise ValueError("frame must not be empty")
    a, b = outcomes(frame, candidate), outcomes(frame, baseline)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(frame), size=(resamples, len(frame)))
    answerable = a["answerable"][picks]
    unanswerable = ~answerable

    def balanced(answered):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (
                (answered & answerable).sum(1) / answerable.sum(1)
                + (~answered & unanswerable).sum(1) / unanswerable.sum(1)
            ) / 2

    diffs = balanced(a["answered"][picks]) - balanced(b["answered"][picks])
    diffs = diffs[np.isfinite(diffs)]
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(diffs, [tail, 100 - tail])
    mean = metrics_at(frame, candidate)["balanced_accuracy"] - metrics_at(frame, baseline)["balanced_accuracy"]
    return PairedDiff(float(mean), float(low), float(high))


def select_threshold(dev: pd.DataFrame, grid=THRESHOLD_GRID, reference: float = EVIDENCE_THRESHOLD) -> float:
    """The grid value with the highest balanced accuracy on dev; ties go to the one nearest `reference` (the
    smallest change from production), then to the lower one. Uses only the frame it is given."""
    if dev.empty:
        raise ValueError("dev must not be empty")
    scored = [(metrics_at(dev, value)["balanced_accuracy"], value) for value in grid]
    best = max(score for score, _ in scored)
    tied = [value for score, value in scored if abs(score - best) < 1e-12]
    return min(tied, key=lambda value: (abs(value - reference), value))


def decide(test: pd.DataFrame, chosen: float, production: float = EVIDENCE_THRESHOLD) -> tuple[float, PairedDiff, str]:
    """Final threshold and the reason. The default changes only if the held-out paired CI of balanced accuracy
    (chosen - production) lies entirely above zero."""
    if chosen == production:
        return production, PairedDiff(0.0, 0.0, 0.0), "dev selection equals production: no change"
    diff = paired_balanced_accuracy_diff(test, chosen, production)
    if diff.low > 0:
        return chosen, diff, "held-out improvement outside the noise: change"
    return production, diff, "held-out difference inside the noise (CI contains or is below 0): keep production"


def _fmt(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.3f}"


def sweep_table(frame: pd.DataFrame, grid=THRESHOLD_GRID) -> pd.DataFrame:
    rows = []
    for value in grid:
        boot = bootstrap_metrics(frame, value)
        row = {"threshold": value}
        for name in METRICS:
            point, low, high = boot[name]
            row[name] = f"{_fmt(point)} [{_fmt(low)}-{_fmt(high)}]"
        rows.append(row)
    return pd.DataFrame(rows)


def run(path: Path = DEFAULT_SET, details: bool = False) -> dict:
    from src.rag.evaluation import production_service

    questions = load_calibration_set(path)
    service = production_service()
    frame = score_questions(service, questions)
    dev, test = (frame[frame["split"] == name].reset_index(drop=True) for name in SPLITS)
    chosen = select_threshold(dev)
    final, diff, reason = decide(test, chosen)
    print(f"set: {path} ({len(frame)} questions: dev {len(dev)}, test {len(test)}); top_k {TOP_K}; seed {SEED}")
    for name, part in (("DEV", dev), ("TEST (held-out)", test)):
        print(
            f"== {name}: answerable {(part['label'] == 'answerable').sum()}, "
            f"unanswerable {(part['label'] == 'unanswerable').sum()}"
        )
        print("retrieval:", {key: round(value, 3) for key, value in retrieval_metrics(part).items()})
        print(sweep_table(part).to_string(index=False))
    print(f"production {EVIDENCE_THRESHOLD}; chosen on dev {chosen}")
    print(f"held-out balanced accuracy chosen - production: {diff.mean:+.3f} [{diff.low:+.3f}, {diff.high:+.3f}]")
    print("held-out paired difference vs production, every grid value (informational, never used to choose):")
    for value in THRESHOLD_GRID:
        grid_diff = paired_balanced_accuracy_diff(test, value, EVIDENCE_THRESHOLD)
        print(f"  {value:.2f}: {grid_diff.mean:+.3f} [{grid_diff.low:+.3f}, {grid_diff.high:+.3f}]")
    print(f"decision: {final} ({reason})")
    if details:
        shown = frame.sort_values("relevance")[["split", "label", "kind", "relevance", "rank", "question"]]
        print(shown.to_string(index=False))
    return {"chosen": chosen, "final": final, "reason": reason, "diff": diff, "frame": frame}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=DEFAULT_SET)
    parser.add_argument("--details", action="store_true", help="lists every question with its raw evidence score")
    args = parser.parse_args()
    run(args.set, args.details)


if __name__ == "__main__":
    main()
