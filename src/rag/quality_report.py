"""Quality report of the RAG: one JSON (artifacts/quality/report.json) and a short Markdown summary, offline and
deterministic (same code, same files, same JSON; only `generated_at` changes).

Usage: uv run python -m src.rag.quality_report [--holdout FILE.json | --no-holdout] [--out DIR]
(the default holdout is data/eval/holdout90.json, versioned; a missing file is an error, and --no-holdout is
recorded in the report as `skipped`, so the holdout is never dropped silently)

What it measures, all through the production /chat service with the offline extractive answerer (no LLM, no network):
- the 65 internal manual questions and the holdout of 90 questions (data/eval/holdout90.json, or --holdout FILE;
  the format of `--questions` in src.rag.evaluation): answer_hit, hit@1, hit@k, MRR, refusals, with a bootstrap 95% CI;
- the follow-up set per split (data/eval/followup.json), with the "none" and "oracle" rewriters as floor and ceiling;
- the hard cases (other products, devices, short questions, tickets of other teams);
- the relevance-threshold sweep and the list of failures (id, category, reason).
The schema is documented by tests/fixtures/quality_report.sample.json (its numbers are illustrative).
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts" / "quality"
DEFAULT_HOLDOUT = ROOT / "data" / "eval" / "holdout90.json"
DIGITS = 4
# Acceptance targets of the KPIs: (operator, value). None = informational.
TARGETS = {"answer_hit": (">=", 0.71), "out_of_scope_answered": ("==", 0.0)}
FAILURE_REASONS = (
    "refused_by_relevance",
    "page_not_in_top_k",
    "answer_lacks_terms",
    "answered_out_of_scope",
    "wrong_evidence",
    "not_as_wanted",
)


# /demo/quality needs strings in `file` and `sha256`: a skipped input uses "" (never null) and `skipped: true`.
SKIPPED_HOLDOUT_INPUT = {"name": "holdout90", "kind": "file", "file": "", "sha256": "", "n": 0, "skipped": True}


def rounded(value: float | None) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), DIGITS)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def bootstrap_ci(values, resamples: int, seed: int, confidence: float) -> list[float] | None:
    """Percentile bootstrap interval of the mean of 0/1 values (fixed seed). None for fewer than 2 values."""
    data = np.asarray(values, dtype=float)
    if data.size < 2:
        return None
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, size=(resamples, data.size))].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return [rounded(low), rounded(high)]


def kpi(
    kpi_id: str, dataset: str, label: str, values, resamples: int, seed: int, confidence: float, ci: bool = True
) -> dict:
    data = [float(value) for value in values]
    value = float(np.mean(data)) if data else None
    target = TARGETS.get(kpi_id)
    if target is None or value is None:
        status = "info"
    else:
        passed = value >= target[1] if target[0] == ">=" else value == target[1]
        status = "pass" if passed else "fail"
    return {
        "id": kpi_id,
        "dataset": dataset,
        "label": label,
        "value": rounded(value),
        "n": len(data),
        "ci95": bootstrap_ci(data, resamples, seed, confidence) if ci and data else None,
        "unit": "ratio",
        "target": {"op": target[0], "value": target[1]} if target else None,
        "status": status,
    }


def question_failures(dataset: str, frame: pd.DataFrame, top_k: int) -> list[dict]:
    rows = []
    for index, row in enumerate(frame.itertuples()):
        reason, detail = None, ""
        if row.group == "manual":
            if row.refused:
                reason, detail = "refused_by_relevance", f"relevance {row.relevance:.3f}"
            elif pd.notna(row.expected_page) and pd.isna(row.rank):
                reason, detail = "page_not_in_top_k", f"page {int(row.expected_page)} not in top-{top_k}"
            elif row.answer_hit is False or row.answer_hit == 0:
                reason, detail = "answer_lacks_terms", f"status {row.status}"
        elif row.group == "out_of_scope" and not row.refused:
            reason, detail = "answered_out_of_scope", f"relevance {row.relevance:.3f}"
        if reason:
            rows.append(
                {
                    "id": f"{dataset}:{index}",
                    "dataset": dataset,
                    "category": row.group,
                    "question": row.question,
                    "reason": reason,
                    "status": row.status or ("refused" if row.refused else "answered"),
                    "expected_page": None if pd.isna(row.expected_page) else int(row.expected_page),
                    "detail": detail,
                }
            )
    return rows


def dataset_block(frame: pd.DataFrame, top_k: int) -> dict:
    manual = frame[frame["group"] == "manual"]
    out_of_scope = frame[frame["group"] == "out_of_scope"]
    paged = manual[manual["expected_page"].notna()]
    answers = manual[manual["answer_hit"].notna()]
    reciprocal = paged["rank"].map(lambda rank: 1 / rank if pd.notna(rank) else 0.0)
    metrics = {
        "answer_hit": rounded(answers["answer_hit"].astype(float).mean()) if len(answers) else None,
        "answered_rate": rounded((answers["status"] == "answered").mean()) if len(answers) else None,
        "hit_at_1": rounded((paged["rank"] == 1).mean()) if len(paged) else None,
        "hit_at_k": rounded(paged["rank"].notna().mean()) if len(paged) else None,
        "mrr": rounded(reciprocal.mean()) if len(paged) else None,
        "false_refusal": rounded(manual["refused"].astype(float).mean()) if len(manual) else None,
        "correct_refusal": rounded(out_of_scope["refused"].astype(float).mean()) if len(out_of_scope) else None,
    }
    return {
        "n_manual": int(len(manual)),
        "n_out_of_scope": int(len(out_of_scope)),
        "n_not_technical": int((frame["group"] == "not_technical").sum()),
        "top_k": top_k,
        "metrics": metrics,
    }


def dataset_kpis(dataset: str, frame: pd.DataFrame, top_k: int, resamples: int, seed: int, confidence: float) -> list:
    manual = frame[frame["group"] == "manual"]
    paged = manual[manual["expected_page"].notna()]
    answers = manual[manual["answer_hit"].notna()]
    out_of_scope = frame[frame["group"] == "out_of_scope"]
    args = (resamples, seed, confidence)
    kpis = []
    if len(answers):
        kpis.append(
            kpi("answer_hit", dataset, "answer_hit (manual questions)", answers["answer_hit"].astype(float), *args)
        )
    if len(out_of_scope):
        kpis.append(
            kpi(
                "out_of_scope_answered",
                dataset,
                "out-of-scope answered from the manual",
                (~out_of_scope["refused"].astype(bool)).astype(float),
                *args,
            )
        )
    if len(paged):
        kpis.append(kpi("hit_at_1", dataset, "hit@1", (paged["rank"] == 1).astype(float), *args))
        kpis.append(kpi("hit_at_k", dataset, f"hit@{top_k}", paged["rank"].notna().astype(float), *args))
        reciprocal = paged["rank"].map(lambda rank: 1 / rank if pd.notna(rank) else 0.0)
        kpis.append(kpi("mrr", dataset, "MRR", reciprocal, *args, ci=False))
    if len(manual):
        kpis.append(kpi("false_refusal", dataset, "manual questions refused", manual["refused"].astype(float), *args))
    return kpis


def sweep_block(dataset: str, frame: pd.DataFrame, current: float) -> dict:
    from src.rag.evaluation import EVIDENCE_SWEEP_THRESHOLDS, refusal_rate

    in_scope = frame[frame["group"] == "manual"]["relevance"]
    unrelated = frame[frame["group"] == "out_of_scope"]["relevance"]
    # /demo/quality needs a number in false_refusal: with no in-scope question there is nothing to sweep (no rows).
    rows = [
        {
            "threshold": threshold,
            "false_refusal": rounded(refusal_rate(in_scope, threshold)),
            "correct_refusal": rounded(refusal_rate(unrelated, threshold)) if len(unrelated) else None,
            "n_in_scope": int(len(in_scope)),
            "n_out_of_scope": int(len(unrelated)),
        }
        for threshold in EVIDENCE_SWEEP_THRESHOLDS
        if len(in_scope)
    ]
    return {"dataset": dataset, "current": current, "rows": rows}


def followup_block(service, resamples: int, seed: int, confidence: float) -> tuple[dict, list]:
    from src.rag.evaluation import FOLLOWUP_SPLITS, evaluate_followups, followup_metrics, load_followup_file

    cases = load_followup_file()
    frames = {name: evaluate_followups(service, cases, name) for name in ("none", "oracle", "followup")}
    metrics = followup_metrics(frames["followup"])
    splits = []
    for row in metrics.to_dict("records"):
        if row["split"] == "all":
            continue
        splits.append(
            {
                "split": row["split"],
                "n": int(row["n"]),
                "n_answer": int(row["n_answer"]),
                "n_refuse": int(row["n_refuse"]),
                **{
                    key: rounded(row[key])
                    for key in (
                        "answer_hit",
                        "false_refusal",
                        "wrong_evidence_out_of_scope",
                        "wrong_evidence_near_domain",
                        "wrong_evidence_ambiguous",
                        "rewritten_rate",
                    )
                },
                "answer_hit_ci95": bootstrap_ci(
                    frames["followup"][
                        (frames["followup"]["split"] == row["split"]) & (frames["followup"]["expect"] == "answer")
                    ]["answer_hit"].astype(float),
                    resamples,
                    seed,
                    confidence,
                ),
            }
        )
    baselines = {}
    for name in ("none", "oracle"):
        table = followup_metrics(frames[name]).set_index("split")
        baselines[name] = {split: {"answer_hit": rounded(table.loc[split, "answer_hit"])} for split in FOLLOWUP_SPLITS}
    frame = frames["followup"]
    failures = []
    for row in frame.itertuples():
        reason = None
        if row.expect == "answer" and not row.answer_hit:
            reason = "answer_lacks_terms"
        elif row.expect == "refuse" and row.answered:
            reason = "wrong_evidence"
        if reason:
            failures.append(
                {
                    "id": f"followup:{row.id}",
                    "dataset": "followup",
                    "category": row.kind,
                    "question": row.question,
                    "reason": reason,
                    "status": row.status,
                    "expected_page": None,
                    "detail": f"split {row.split}; resolution {row.resolution}",
                }
            )
    return {"rewriter": "followup", "splits": splits, "baselines": baselines}, failures


def hard_cases_block(service) -> tuple[dict, list]:
    from src.rag.evaluation import TechnicalPredictor, evaluate_hard_cases, hard_case_metrics

    frame = evaluate_hard_cases(service, TechnicalPredictor())
    metrics = hard_case_metrics(frame)
    wanted = {
        "other_product": frame["status"] != "answered",
        "non_technical": frame["status"] == "routed",
        "device": frame["status"] == "answered",
        "short": (frame["status"] == "answered") & frame["cites_expected"],
    }
    rows = [
        {
            "group": row["group"],
            "batch": row["batch"],
            "n": int(row["n"]),
            "as_wanted": rounded(row["as_wanted"]),
            "answered": rounded(row["answered"]),
            "routed": rounded(row["routed"]),
            "refused": rounded(row["refused"]),
        }
        for row in metrics.to_dict("records")
    ]
    failures = []
    for position, row in enumerate(frame.itertuples()):
        if not wanted[row.group][row.Index]:
            failures.append(
                {
                    "id": f"hard_cases:{position}",
                    "dataset": "hard_cases",
                    "category": row.group,
                    "question": row.question,
                    "reason": "not_as_wanted",
                    "status": row.status,
                    "expected_page": None,
                    "detail": f"batch {row.batch}",
                }
            )
    return {"predictor": "always-technical", "groups": rows}, failures


def build_report(holdout: Path | None = None) -> dict:
    if holdout is not None and not Path(holdout).is_file():  # fail before loading any model
        raise FileNotFoundError(f"holdout file not found: {holdout} (use --no-holdout to skip it explicitly)")
    from src.config import (
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        EMBEDDING_MODEL,
        EVIDENCE_THRESHOLD,
        MANUALS_DIR,
        TOP_K,
    )
    from src.rag.evaluation import (
        BOOTSTRAP_CONFIDENCE,
        BOOTSTRAP_RESAMPLES,
        BOOTSTRAP_SEED,
        EVAL_QUESTIONS,
        EXPECTED_TERMS,
        FOLLOWUP_FILE,
        FileQuestion,
        evaluate_question_file,
        load_question_file,
        production_service,
    )

    service = production_service(hybrid=True)
    resamples, seed, confidence = BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, BOOTSTRAP_CONFIDENCE
    internal = [FileQuestion(q, "manual", page, tuple(EXPECTED_TERMS[q])) for q, page in EVAL_QUESTIONS]
    datasets = {"internal65": internal}
    inputs = [
        {
            "name": "internal65",
            "kind": "builtin",
            "file": "src/rag/evaluation.py",
            "sha256": sha256_json([[q, p, list(EXPECTED_TERMS[q])] for q, p in EVAL_QUESTIONS]),
            "n": len(internal),
        }
    ]
    if holdout is None:  # asked for explicitly (--no-holdout): say so in the report, never skip it silently
        inputs.append(SKIPPED_HOLDOUT_INPUT.copy())
    else:
        datasets["holdout90"] = load_question_file(Path(holdout))
        inputs.append(
            {
                "name": "holdout90",
                "kind": "file",
                "file": Path(holdout).name,
                "sha256": sha256_of(Path(holdout)),
                "n": len(datasets["holdout90"]),
            }
        )
    inputs.append(
        {
            "name": "followup",
            "kind": "file",
            "file": "data/eval/followup.json",
            "sha256": sha256_of(FOLLOWUP_FILE),
            "n": len(json.loads(FOLLOWUP_FILE.read_text(encoding="utf-8"))),
        }
    )
    inputs.append(
        {
            "name": "manual",
            "kind": "file",
            "file": f"manuals/{sorted(p.name for p in Path(MANUALS_DIR).glob('*.pdf'))[0]}",
            "sha256": sha256_of(sorted(Path(MANUALS_DIR).glob("*.pdf"))[0]),
            "n": 1,
        }
    )

    kpis, blocks, failures = [], {}, []
    sweep = None
    primary = "holdout90" if "holdout90" in datasets else "internal65"
    frames = {}
    for name, questions in datasets.items():
        frame, _ = evaluate_question_file(service, None, questions)
        frames[name] = frame
        blocks[name] = dataset_block(frame, service.top_k)
        failures += question_failures(name, frame, service.top_k)
    kpis = dataset_kpis(primary, frames[primary], service.top_k, resamples, seed, confidence)
    sweep = sweep_block(primary, frames[primary], EVIDENCE_THRESHOLD)
    followup, followup_failures = followup_block(service, resamples, seed, confidence)
    hard_cases, hard_failures = hard_cases_block(service)
    failures += followup_failures + hard_failures
    return {
        "schema_version": SCHEMA_VERSION,
        "is_sample": False,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "config": {
            "manual": inputs[-1]["file"].split("/")[-1],
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "relevance_threshold": EVIDENCE_THRESHOLD,
            "embedding_model": EMBEDDING_MODEL,
            "answerer": "offline-extractive",
            "bootstrap_resamples": resamples,
            "confidence": confidence,
        },
        "inputs": inputs,
        "kpis": kpis,
        "datasets": blocks,
        "followup": followup,
        "hard_cases": hard_cases["groups"],
        "hard_cases_predictor": hard_cases["predictor"],
        "threshold_sweep": sweep,
        "failures": failures,
        "failure_reasons": list(FAILURE_REASONS),
    }


def to_markdown(report: dict) -> str:
    lines = [
        "# Relatório de qualidade do RAG",
        "",
        f"Gerado em {report['generated_at']} (offline, semente {report['seed']}, "
        f"chunk {report['config']['chunk_size']}/{report['config']['chunk_overlap']}, "
        f"limiar {report['config']['relevance_threshold']}).",
        "",
        "## KPIs",
        "",
        "| KPI | Conjunto | Valor | N | IC 95% | Meta | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in report["kpis"]:
        ci = "—" if item["ci95"] is None else f"[{item['ci95'][0]:.3f}; {item['ci95'][1]:.3f}]"
        target = "—" if item["target"] is None else f"{item['target']['op']} {item['target']['value']}"
        lines.append(
            f"| {item['label']} | {item['dataset']} | {item['value']:.3f} | {item['n']} | {ci} | {target} | "
            f"{item['status']} |"
        )
    lines += [
        "",
        "## Follow-up por split",
        "",
        "| Split | N | answer_hit | falsa recusa | evidência errada (fora de escopo) |",
    ]
    lines.append("|---|---|---|---|---|")
    for row in report["followup"]["splits"]:
        lines.append(
            f"| {row['split']} | {row['n']} | {row['answer_hit']} | {row['false_refusal']} | "
            f"{row['wrong_evidence_out_of_scope']} |"
        )
    lines += ["", "## Entradas", "", "| Nome | Arquivo | N | sha256 |", "|---|---|---|---|"]
    for item in report["inputs"]:
        if item.get("skipped"):
            lines.append(f"| {item['name']} | **IGNORADO** (--no-holdout) | 0 | - |")
        else:
            lines.append(f"| {item['name']} | {item['file']} | {item['n']} | `{item['sha256'][:16]}` |")
    lines += [
        "",
        f"## Falhas ({len(report['failures'])})",
        "",
        "| Id | Categoria | Motivo | Pergunta |",
        "|---|---|---|---|",
    ]
    for item in report["failures"]:
        lines.append(f"| {item['id']} | {item['category']} | {item['reason']} | {item['question'][:90]} |")
    return "\n".join(lines) + "\n"


# Top-level keys /demo/quality requires (api/routes/demo.py::_QualityReport); a file without them is not a report.
REQUIRED_KEYS = ("schema_version", "generated_at", "inputs", "kpis", "threshold_sweep", "failures", "failure_reasons")


def atomic_write(path: Path, data: bytes) -> None:
    """Write to a temp file in the same folder and rename it over `path`: readers never see a half-written file.

    mkstemp creates the file as 0600; the final mode is the one of the file being replaced, or 0666 minus the umask for
    a new file, so the API (another user in Docker) can read it."""
    if path.exists():
        mode = path.stat().st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def is_valid_report(path: Path) -> bool:
    """True if `path` is a JSON object with the top-level keys the quality screen needs."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and all(key in data for key in REQUIRED_KEYS)


def write_report(report: dict, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "report.json", out / "report.md"
    if json_path.is_file() and is_valid_report(json_path):  # keep the last run so the UI can show deltas
        atomic_write(out / "previous.json", json_path.read_bytes())
    atomic_write(json_path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    atomic_write(md_path, to_markdown(report).encode("utf-8"))
    return json_path, md_path


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT, help="question file (default: versioned)")
    parser.add_argument("--no-holdout", action="store_true", help="skip the holdout; recorded in the report")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.no_holdout:
        print("WARNING: holdout skipped (--no-holdout): no out-of-scope KPI, no threshold sweep", file=sys.stderr)
    report = build_report(None if args.no_holdout else args.holdout)
    json_path, md_path = write_report(report, args.out)
    print(f"wrote {json_path} and {md_path}")
    for item in report["kpis"]:
        print(f"{item['id']} [{item['dataset']}]: {item['value']} (n={item['n']}) {item['status']}")


if __name__ == "__main__":
    main()
