"""Offline retrain with the human re-labels: compares the new champion with the current one and promotes only if the
gain is statistically significant. No network, no LLM key.

Usage:
    uv run python -m src.ml.relabel.retrain [--model tfidf_logreg] [--no-promote] [--no-mlflow]
    uv run python -m src.ml.relabel.retrain --simulate-reviews 1500   # demo with true labels; never promotes

What it does (docs/relabel-retrain.md):
1. loads the label set (src/ml/relabel/labelset.py) and joins it to the dataset: a review of a ticket already in the
   dataset corrects its label, any other review is a new row. Without reviews it writes a "skipped" report and stops;
2. groups ALL rows (dataset + reviews) by near-duplicates (dedup.py) and takes ONE grouped holdout: a group, and so a
   review and its near-duplicates, is never on both sides, and both models are scored on the same test rows;
3. "current" = the same pipeline trained on the train rows with the ORIGINAL labels and without the new rows;
   "candidate" = trained on the same rows with the corrected labels plus the new ones (the test rows keep the
   corrected labels for both). Both go through train._fit_candidate (grouped CV, calibration, routing threshold);
4. F1 macro with 95% bootstrap interval by group, the paired difference (same resampled groups for both models) and
   the /triage p95 latency (TestClient, interleaved rounds);
5. promotes (model files + MLflow registry alias "champion") only if every check of `decide` holds.
"""

import argparse
import hashlib
import json
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.config import (
    DATASET_FILE,
    DATASET_REPO,
    LANGUAGE,
    MAX_TICKET_CHARS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    REGISTERED_MODEL,
    ROOT,
    SEED,
    TARGET,
    TECHNICAL_QUEUES,
    TEST_SIZE,
)
from src.ml.evaluation.metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    _macro_f1_from_codes,
    bootstrap_metrics,
    classification_metrics,
    technical_metrics,
)
from src.ml.preprocessing.dataset import MIN_CLEAN_CHARS
from src.ml.preprocessing.text import clean_text
from src.ml.relabel.labelset import LABELSET_PATH, LabelSet, load_labelset
from src.ml.training.dedup import (
    DEDUP_THRESHOLD,
    group_stats,
    grouped_holdout,
    leakage_check,
    similarity_groups,
    text_hash,
)
from src.ml.training.pipelines import TEXT_COLUMN, candidate_pipelines

REPORT_DIR = ROOT / "reports"
REPORT_NAME = "relabel_retrain"
DEFAULT_MODEL = "tfidf_logreg"
SCHEMA_VERSION = 1
ALPHA_CI = (2.5, 97.5)  # 95% interval; promote only if its LOWER end of the F1 macro gain is above MIN_GAIN
MIN_GAIN = 0.0
LATENCY_MAX_RATIO = 2.0  # "do not double" (README, Custo em latência)
LATENCY_SLACK_MS = 1.0  # a 0.3 ms model may not be called "doubled" by timer noise
LATENCY_WARMUP, LATENCY_REQUESTS, LATENCY_ROUNDS = 30, 300, 3


# --- 1. dataset + reviews ---------------------------------------------------------------------------------------


def build_augmented(base: pd.DataFrame, labelset: LabelSet) -> tuple[pd.DataFrame, dict]:
    """Dataset + reviews. Columns: text, clean_text, label (the best known), label_original (None for a new row),
    source ("base" or "review")."""
    frame = base[["text", "clean_text", "label"]].copy()
    frame["label_original"] = frame["label"]
    frame["source"] = "base"
    position: dict[str, list[int]] = {}
    for index, text in enumerate(frame["clean_text"]):
        position.setdefault(text, []).append(index)
    new_rows, corrected, confirmed, too_short = [], 0, 0, 0
    seen_new: dict[str, int] = {}
    for record in labelset.records:
        cleaned = clean_text(record["text"])
        if len(cleaned) < MIN_CLEAN_CHARS:
            too_short += 1
        elif cleaned in position:  # a ticket of the dataset: the human label replaces the original one
            column = frame.columns.get_loc("label")
            if all(frame.iat[index, column] == record["label"] for index in position[cleaned]):
                confirmed += 1
            else:
                corrected += 1
                for index in position[cleaned]:  # every copy of a duplicated text gets the human label
                    frame.iat[index, column] = record["label"]
                    frame.iat[index, frame.columns.get_loc("source")] = "base_corrected"
        elif cleaned in seen_new:  # two reviews that clean to the same text: the later id wins
            new_rows[seen_new[cleaned]]["label"] = record["label"]
        else:
            seen_new[cleaned] = len(new_rows)
            new_rows.append(
                {
                    "text": record["text"],
                    "clean_text": cleaned,
                    "label": record["label"],
                    "label_original": None,
                    "source": "review",
                }  # fmt: skip
            )
    if new_rows:
        frame = pd.concat([frame, pd.DataFrame(new_rows)], ignore_index=True)
    info = {
        "reviews": len(labelset),
        "new_rows": len(new_rows),
        "corrected_base_rows": corrected,
        "confirmed_base_rows": confirmed,
        "dropped_too_short": too_short,
    }
    return frame, info


def simulate_labelset(base: pd.DataFrame, n: int, seed: int = SEED) -> tuple[pd.DataFrame, LabelSet]:
    """DEMO ONLY: `n` dataset rows are taken out of the base and handed back as "reviews" with their true label, so
    the effect of extra labelled data can be measured without inventing human reviews. Never promotes."""
    picked = np.random.default_rng(seed).choice(len(base), size=min(n, len(base)), replace=False)
    records = [
        {"id": text_hash(base.iat[i, base.columns.get_loc("clean_text")])[:16], "text": base.iat[i, 0],
         "label": base.iat[i, base.columns.get_loc("label")]}
        for i in sorted(picked)
    ]  # fmt: skip
    return base.drop(base.index[sorted(picked)]).reset_index(drop=True), LabelSet(records)


# --- 2. leak-free split, one for both models --------------------------------------------------------------------


def make_split(frame: pd.DataFrame, embed) -> dict:
    vectors = embed(frame["clean_text"])
    groups = similarity_groups(vectors, frame["clean_text"], DEDUP_THRESHOLD)
    train, test = grouped_holdout(frame["label"].to_numpy(), groups)
    crossing = leakage_check(groups, train, test)
    train_hashes = {text_hash(t) for t in frame["clean_text"].iloc[train]}
    shared_text = sum(text_hash(t) in train_hashes for t in frame["clean_text"].iloc[test])
    if crossing or shared_text:
        raise RuntimeError(f"Vazamento: {crossing} grupo(s) e {shared_text} texto(s) em treino e teste.")
    return {
        "groups": groups, "train": train, "test": test, "crossing": crossing, "shared_text": shared_text,
        "stats": group_stats(groups),
    }  # fmt: skip


# --- 3. paired comparison ---------------------------------------------------------------------------------------


def paired_group_bootstrap(
    y_true, pred_current, pred_candidate, classes, groups, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
) -> dict:
    """F1 macro gain (candidate - current) with a 95% percentile interval. Whole groups are resampled and BOTH models
    are scored on the same resample, so the gain is not blurred by the variance both share."""
    lookup = {label: index for index, label in enumerate(np.asarray(classes))}
    truth = np.array([lookup[v] for v in np.asarray(y_true)])
    a = np.array([lookup[v] for v in np.asarray(pred_current)])
    b = np.array([lookup[v] for v in np.asarray(pred_candidate)])
    k = len(lookup)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    gains = np.empty(resamples)
    for draw in range(resamples):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        gains[draw] = _macro_f1_from_codes(truth[rows], b[rows], k) - _macro_f1_from_codes(truth[rows], a[rows], k)
    low, high = np.percentile(gains, ALPHA_CI)
    return {
        "value": float(_macro_f1_from_codes(truth, b, k) - _macro_f1_from_codes(truth, a, k)),
        "low": float(low), "high": float(high), "share_of_resamples_above_zero": float((gains > 0).mean()),
        "unit": "group", "n_groups": len(members), "resamples": int(resamples), "seed": int(seed),
    }  # fmt: skip


def decide(
    *,
    reviews_in_train: int,
    delta: dict,
    technical_current: float,
    technical_candidate: float,
    cv_f1_current: float,
    cv_f1_candidate: float,
    p95_current: float | None,
    p95_candidate: float | None,
    simulated: bool,
) -> dict:
    """Every check must hold. The gain must be significant (95% interval above MIN_GAIN), not just positive. The paired
    interval only covers the sampling of the TEST groups, not the training variance (folds, calibration), so the
    development metric (grouped CV, no test involved) must agree: a test gain the CV does not see is noise."""
    latency_ok = (
        p95_current is not None
        and p95_candidate is not None
        and p95_candidate <= max(LATENCY_MAX_RATIO * p95_current, p95_current + LATENCY_SLACK_MS)
    )
    checks = {
        "not_simulated": not simulated,
        "reviews_in_train": reviews_in_train > 0,
        "f1_gain_significant": delta["low"] > MIN_GAIN,
        "cv_f1_not_lower": cv_f1_candidate >= cv_f1_current - 1e-9,
        "technical_accuracy_not_lower": technical_candidate >= technical_current - 1e-9,
        "latency_p95_not_doubled": bool(latency_ok),
    }
    failed = [name for name, ok in checks.items() if not ok]
    return {"promote": not failed, "checks": checks, "failed": failed}


# --- 4. latency of /triage --------------------------------------------------------------------------------------


def measure_latency(predictors: dict, texts: list[str], requests: int = LATENCY_REQUESTS,
                    warmup: int = LATENCY_WARMUP, rounds: int = LATENCY_ROUNDS) -> dict:  # fmt: skip
    """p50/p95 in ms of POST /triage through the real router (masking + cleaning + model). Rounds are interleaved
    between the models and the median of the per-round p95 is kept, so a slow moment hits both."""
    from api.routes.triage import router

    clients = {}
    for name, predictor in predictors.items():
        app = FastAPI()
        app.include_router(router)
        app.state.predictor = predictor
        clients[name] = TestClient(app)
    pool = [t[:MAX_TICKET_CHARS] for t in texts] or ["printer is broken"]
    samples: dict[str, list[tuple[float, float]]] = {name: [] for name in clients}
    for client in clients.values():
        for index in range(warmup):
            client.post("/triage", json={"text": pool[index % len(pool)]})
    for _ in range(rounds):
        for name, client in clients.items():
            times = []
            for index in range(requests):
                started = time.perf_counter()
                response = client.post("/triage", json={"text": pool[index % len(pool)]})
                times.append((time.perf_counter() - started) * 1000)
                response.raise_for_status()
            samples[name].append((float(np.percentile(times, 50)), float(np.percentile(times, 95))))
    return {
        name: {
            "p50_ms": round(statistics.median(p[0] for p in rounds_), 3),
            "p95_ms": round(statistics.median(p[1] for p in rounds_), 3),
            "requests_per_round": requests,
            "rounds": rounds,
        }  # fmt: skip
        for name, rounds_ in samples.items()
    }


# --- 5. the run -------------------------------------------------------------------------------------------------


def _arm_metrics(y_test, fit, groups_test, classes) -> dict:
    metrics = classification_metrics(y_test, fit["predictions"])
    boot = bootstrap_metrics(np.asarray(y_test), fit["predictions"], fit["proba"], classes, groups=groups_test)
    return {
        "unit": boot["unit"],
        "f1_macro": boot["f1_macro"],
        "accuracy": boot["accuracy"],
        "f1_weighted": metrics["f1_weighted"],
        "technical_accuracy": technical_metrics(y_test, fit["predictions"], TECHNICAL_QUEUES)["accuracy"],
        "cv_f1_macro_mean": fit["cv_f1_macro_mean"],
        "cv_technical_accuracy": fit["cv_technical_accuracy"],
        "calibration_method": fit["calibration_method"],
        "routing_top2_threshold": fit["routing"]["chosen"],
    }


def _hash_texts(texts, labels=None) -> str:
    """Order-free digest of the texts (and, when given, of their labels)."""
    labels = [""] * len(texts) if labels is None else list(labels)
    joined = "\n".join(sorted(f"{text_hash(t)}\t{label}" for t, label in zip(texts, labels, strict=True)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _digest(section: dict) -> str:
    return hashlib.sha256(json.dumps(section, sort_keys=True, default=float).encode("utf-8")).hexdigest()[:16]


def skipped_report(labelset: LabelSet, reason: str, model: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "status": "skipped", "reason": reason, "model": model,
        "labelset": {"version": labelset.version, "reviews": len(labelset), "skipped_lines": labelset.skipped_lines},
        "promoted": False, "simulated": False,
    }  # fmt: skip


def run_retrain(
    base: pd.DataFrame,
    labelset: LabelSet,
    embed,
    model_name: str = DEFAULT_MODEL,
    simulated: bool = False,
    resamples: int = BOOTSTRAP_RESAMPLES,
    latency: dict | None = None,
) -> tuple[dict, dict | None]:
    """Returns (report, candidate fit or None). `latency` overrides the latency settings (tests)."""
    if len(labelset) == 0:
        return skipped_report(labelset, "no_reviews", model_name), None
    frame, info = build_augmented(base, labelset)
    if info["new_rows"] + info["corrected_base_rows"] == 0:
        return skipped_report(labelset, "reviews_change_nothing", model_name) | {"augmentation": info}, None
    split = make_split(frame, embed)
    train, test, groups = split["train"], split["test"], split["groups"]
    labels = sorted(frame["label"].unique())
    x_all = frame[[TEXT_COLUMN]]
    x_train, x_test = x_all.iloc[train], x_all.iloc[test]
    y_test = frame["label"].iloc[test]
    original = frame["label_original"].iloc[train]
    old_rows = original.notna().to_numpy()  # the "current" model never saw the new rows nor the corrections
    pipeline = candidate_pipelines(SEED)[model_name]
    with ThreadPoolExecutor(max_workers=2) as pool:
        from src.ml.training.train import _fit_candidate

        current_job = pool.submit(
            _fit_candidate, model_name, clone(pipeline), x_train[old_rows], original[old_rows], x_test, y_test, labels,
            groups[train][old_rows],
        )  # fmt: skip
        candidate_job = pool.submit(
            _fit_candidate, model_name, clone(pipeline), x_train, frame["label"].iloc[train], x_test, y_test, labels,
            groups[train],
        )  # fmt: skip
        current, candidate = current_job.result(), candidate_job.result()
    classes = candidate["classes"]
    groups_test = groups[test]
    # Common base: both OOF predictions scored against the CORRECTED labels, on the rows both models trained on.
    truth = frame["label"].iloc[train].to_numpy()
    cv_current = float(f1_score(truth[old_rows], current["oof_predictions"], average="macro"))
    cv_candidate = float(f1_score(truth[old_rows], np.asarray(candidate["oof_predictions"])[old_rows], average="macro"))
    arms = {
        "current": _arm_metrics(y_test, current, groups_test, classes) | {"cv_f1_macro_corrected": cv_current},
        "candidate": _arm_metrics(y_test, candidate, groups_test, classes) | {"cv_f1_macro_corrected": cv_candidate},
    }
    delta = paired_group_bootstrap(y_test, current["predictions"], candidate["predictions"], classes, groups_test,
                                   resamples)  # fmt: skip
    sources = frame["source"].iloc[train]
    reviews_in_train = int((sources != "base").sum())
    deterministic = {
        "config": {
            "model": model_name, "seed": SEED, "test_size": TEST_SIZE, "dedup_threshold": DEDUP_THRESHOLD,
            "bootstrap_resamples": resamples, "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "dataset": {
            "base_rows": len(base),
            "base_sha256": _hash_texts(base["clean_text"], base["label"]),
        },
        "labelset": {
            "version": labelset.version, **info, "by_label": labelset.label_counts(),
            "skipped_lines": labelset.skipped_lines, "reviews_in_train": reviews_in_train,
            "reviews_in_test": int((frame["source"].iloc[test] != "base").sum()),
        },
        "split": {
            "n_train": len(train), "n_test": len(test), "n_train_current": int(old_rows.sum()), **split["stats"],
            "groups_crossing_train_test": split["crossing"], "texts_shared_train_test": split["shared_text"],
        },
        "current": arms["current"], "candidate": arms["candidate"], "delta_f1_macro": delta,
    }  # fmt: skip
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "evaluated",
        "simulated": simulated,
        **deterministic,
        "digest": _digest(deterministic),
    }
    texts_for_latency = frame["text"].iloc[test].tolist()[:LATENCY_REQUESTS]
    from src.ml.prediction.predictor import TriagePredictor

    predictors = {
        "current": TriagePredictor(current["model"], {"model_name": model_name}),
        "candidate": TriagePredictor(candidate["model"], {"model_name": model_name}),
    }
    report["latency_triage"] = measure_latency(predictors, texts_for_latency, **(latency or {}))
    report["decision"] = decide(
        reviews_in_train=reviews_in_train, delta=delta,
        technical_current=arms["current"]["technical_accuracy"],
        technical_candidate=arms["candidate"]["technical_accuracy"],
        cv_f1_current=arms["current"]["cv_f1_macro_corrected"],
        cv_f1_candidate=arms["candidate"]["cv_f1_macro_corrected"],
        p95_current=report["latency_triage"]["current"]["p95_ms"],
        p95_candidate=report["latency_triage"]["candidate"]["p95_ms"], simulated=simulated,
    )  # fmt: skip
    report["promoted"] = False
    report["_labels"] = labels
    candidate["_y_test"], candidate["_labels"] = y_test, labels
    return report, candidate


# --- 6. promotion, MLflow, report files -------------------------------------------------------------------------


def promote_files(candidate: dict, report: dict, model_path: Path = MODEL_PATH, metadata_path: Path | None = None,
                  version: int | None = None, run_id: str | None = None) -> dict:  # fmt: skip
    """Writes the candidate where the API loads it; the previous files stay next to it (`*.previous.*`) to roll back."""
    metadata_path = metadata_path or model_path.with_suffix(".json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (model_path, metadata_path):
        if path.exists():
            shutil.copy2(path, path.with_name(f"{path.stem}.previous{path.suffix}"))
    joblib.dump(candidate["model"], model_path)
    y_test = candidate["_y_test"]
    scores = classification_metrics(y_test, candidate["predictions"])
    arm = report["candidate"]
    metadata = {
        "model_name": report["config"]["model"],
        "registered_model": REGISTERED_MODEL,
        "registered_version": version,
        "mlflow_run_id": run_id,
        "metrics": {key: round(scores[key], 4) for key in ("accuracy", "f1_macro", "f1_weighted")},
        "metrics_split": "leak-free (grouped near-duplicates), dataset + human re-labels",
        "cv_f1_macro_mean": round(arm["cv_f1_macro_mean"], 4),
        "cv_f1_macro_corrected": round(arm["cv_f1_macro_corrected"], 4),
        "cv_technical_accuracy": round(arm["cv_technical_accuracy"], 4),
        "technical_accuracy": round(arm["technical_accuracy"], 4),
        "calibration": {
            "method": candidate["calibration_method"],
            "ece_before": round(candidate["ece_before"], 4),
            "ece_after": round(candidate["ece_after"], 4),
        },
        "routing_top2_threshold": candidate["routing"]["chosen"],
        "labels": candidate["_labels"],
        "dataset": f"{DATASET_REPO}/{DATASET_FILE} (language={LANGUAGE}, target={TARGET}) + human re-labels",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "relabel": {"labelset_version": report["labelset"]["version"], "report_digest": report["digest"],
                    "reviews_in_train": report["labelset"]["reviews_in_train"]},
    }  # fmt: skip
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


class MlflowPromotionError(Exception):
    """Registration/alias failed after the run started; keeps what really happened for the report."""

    def __init__(self, cause: Exception, run_id: str, version: int | None, alias_set: bool):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.run_id, self.version, self.alias_set = run_id, version, alias_set


def restore_champion_files(model_path: Path, metadata_path: Path, existed: dict) -> str:
    """Puts the previous champion back where the API loads it (or removes the new files if there was none).

    Returns what really happened: "restored" (some old file copied back), "removed_new_files" (there was no champion,
    the new files were deleted) or "nothing_to_restore"."""
    restored = removed = False
    for path in (model_path, metadata_path):
        previous = path.with_name(f"{path.stem}.previous{path.suffix}")
        if existed.get(path) and previous.exists():
            shutil.copy2(previous, path)
            restored = True
        elif not existed.get(path) and path.exists():
            path.unlink()
            removed = True
    return "restored" if restored else "removed_new_files" if removed else "nothing_to_restore"


def cleanup_previous_files(model_path: Path, metadata_path: Path, report: dict | None = None) -> None:
    """Deletes the `*.previous.*` backups of exactly these two files (same directory as the model, nothing else).

    Best effort: a failure is recorded in `report["cleanup_error"]` and never changes the promotion outcome."""
    for path in (model_path, metadata_path):
        try:
            path.with_name(f"{path.stem}.previous{path.suffix}").unlink(missing_ok=True)
        except OSError as exc:
            if report is not None:
                report["cleanup_error"] = f"{type(exc).__name__}: {exc}"


def log_to_mlflow(
    report: dict, files: list[Path], candidate: dict | None = None, register: bool = False, on_registered=None
) -> dict:
    """One run per execution (also the skipped ones); the model is logged and aliased "champion" only on promotion."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    from src.ml.training.train import _pip_requirements, setup_mlflow, trusted_types

    experiment_id = setup_mlflow()
    with mlflow.start_run(experiment_id=experiment_id, run_name="relabel-retrain") as run:
        mlflow.set_tags({"kind": "relabel_retrain", "status": report["status"], "simulated": str(report["simulated"]),
                         "promoted": "False", "labelset_version": report["labelset"]["version"]})  # fmt: skip
        mlflow.log_params(
            {
                "model": report.get("model") or report["config"]["model"],
                "labelset_version": report["labelset"]["version"],
                "reviews": report["labelset"]["reviews"],
                "seed": SEED,
                "dedup_threshold": DEDUP_THRESHOLD,
            }
        )
        if report["status"] == "evaluated":
            latency = report["latency_triage"]
            mlflow.log_metrics(
                {
                    "f1_macro_current": report["current"]["f1_macro"]["value"],
                    "f1_macro_candidate": report["candidate"]["f1_macro"]["value"],
                    "f1_gain": report["delta_f1_macro"]["value"],
                    "f1_gain_low": report["delta_f1_macro"]["low"],
                    "f1_gain_high": report["delta_f1_macro"]["high"],
                    "p95_ms_current": latency["current"]["p95_ms"],
                    "p95_ms_candidate": latency["candidate"]["p95_ms"],
                    "groups_crossing_train_test": report["split"]["groups_crossing_train_test"],
                    "promoted": 0.0,  # becomes 1.0 only after the alias is written
                }
            )
        for file in files:
            mlflow.log_artifact(str(file), artifact_path="relabel")
        out = {"run_id": run.info.run_id, "version": None}
        if register and candidate is not None:
            version_number, alias_set = None, False
            try:
                model, sample = candidate["model"], candidate["sample"]
                info = mlflow.sklearn.log_model(
                    model, name="model", signature=infer_signature(sample, model.predict(sample)),
                    input_example=sample.iloc[:2], skops_trusted_types=trusted_types(model),
                    pip_requirements=_pip_requirements(),
                )  # fmt: skip
                version = mlflow.register_model(info.model_uri, REGISTERED_MODEL)
                version_number = int(version.version)
                client = MlflowClient()
                if on_registered is not None:
                    on_registered(version_number, run.info.run_id)  # files first, alias last
                client.set_registered_model_alias(REGISTERED_MODEL, "champion", version.version)
                alias_set = True
                mlflow.set_tag("promoted", "True")  # only now that the alias exists
                mlflow.log_metric("promoted", 1.0)
                client.set_model_version_tag(
                    REGISTERED_MODEL, version.version, "labelset_version", report["labelset"]["version"]
                )
            except Exception as exc:
                raise MlflowPromotionError(exc, run.info.run_id, version_number, alias_set) from exc
            out["version"] = version_number
    return out


def promotion_failure_lines(report: dict) -> list[str]:
    if not report.get("promotion_error"):
        return []
    state = (
        "o alias `champion` JÁ foi movido para a nova versão (só um passo posterior falhou)"
        if report.get("champion_alias_set")
        else "o alias `champion` não foi movido"
        + ("; arquivos do modelo anterior restaurados" if report.get("model_files_restored") else "")
        + (
            "; arquivos novos removidos (não havia campeão anterior)"
            if report.get("model_files_action") == "removed_new_files"
            else ""
        )
    )
    return [f"**Promoção NÃO concluída**: `{report['promotion_error']}`. Estado real: {state}.", ""]


def render_markdown(report: dict) -> str:
    if report["status"] == "skipped":
        return (f"# Re-treino com re-rótulos\n\nPulado: `{report['reason']}`. Conjunto de rótulos "
                f"`{report['labelset']['version']}` com {report['labelset']['reviews']} revisão(ões). "
                "Nada foi treinado nem promovido.\n")  # fmt: skip
    cur, cand, delta = report["current"], report["candidate"], report["delta_f1_macro"]
    lat, dec, lset, split = report["latency_triage"], report["decision"], report["labelset"], report["split"]

    def f1(arm):
        value = arm["f1_macro"]
        return f"{value['value']:.4f} [{value['low']:.4f}–{value['high']:.4f}]"

    rows = "\n".join(f"| {name} | {'✓' if ok else '✗'} |" for name, ok in dec["checks"].items())
    head = "**SIMULAÇÃO** (rótulos verdadeiros do dataset, nunca promove). " if report["simulated"] else ""
    verdict = "**PROMOVER**" if dec["promote"] else f"**NÃO promover** (falhou: {', '.join(dec['failed'])})"
    cross, shared = split["groups_crossing_train_test"], split["texts_shared_train_test"]
    return "\n".join(
        [
            "# Re-treino com re-rótulos",
            "",
            f"{head}Modelo: `{report['config']['model']}` · conjunto de rótulos `{lset['version']}` · "
            f"digest `{report['digest']}`",
            "",
            f"- Revisões: {lset['reviews']} ({lset['new_rows']} linhas novas, {lset['corrected_base_rows']} correções, "
            f"{lset['confirmed_base_rows']} confirmações); {lset['reviews_in_train']} no treino e "
            f"{lset['reviews_in_test']} no teste.",
            f"- Divisão por grupos de quase duplicatas: treino {split['n_train']}, teste {split['n_test']}; "
            f"grupos que cruzam: **{cross}**; textos iguais nos dois lados: **{shared}**.",
            "",
            "| | atual | candidato |",
            "|---|---:|---:|",
            f"| F1 macro [IC95% por grupo] | {f1(cur)} | {f1(cand)} |",
            f"| Acerto técnico x não | {cur['technical_accuracy']:.4f} | {cand['technical_accuracy']:.4f} |",
            f"| F1 macro na VC (base de cada um) | {cur['cv_f1_macro_mean']:.4f} | {cand['cv_f1_macro_mean']:.4f} |",
            "| F1 macro na VC (rótulos corrigidos, base comum) "
            f"| {cur['cv_f1_macro_corrected']:.4f} | {cand['cv_f1_macro_corrected']:.4f} |",
            f"| p95 do /triage (ms) | {lat['current']['p95_ms']} | {lat['candidate']['p95_ms']} |",
            "",
            f"Ganho de F1 macro (pareado, por grupo): **{delta['value']:+.4f}** "
            f"[{delta['low']:+.4f}, {delta['high']:+.4f}]; "
            f"{delta['share_of_resamples_above_zero']:.1%} das reamostragens acima de zero.",
            "",
            "| Critério de promoção | ok |",
            "|---|:-:|",
            rows,
            "",
            f"Decisão: {verdict}. A latência é medida e varia entre execuções; o digest cobre só o determinístico.",
            "",
            *promotion_failure_lines(report),
        ]
    )


def write_reports(report: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in report.items() if not k.startswith("_")}
    json_path, md_path = out_dir / f"{REPORT_NAME}.json", out_dir / f"{REPORT_NAME}.md"
    json_path.write_text(
        json.dumps(public, ensure_ascii=False, indent=2, sort_keys=True, default=float), encoding="utf-8"
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return [json_path, md_path]


def _rollback_files(report: dict, existed: dict) -> None:
    """Restores the champion files and records what really happened; keeps the backups if the restore failed."""
    try:
        action = restore_champion_files(MODEL_PATH, MODEL_METADATA_PATH, existed)
        report["model_files_action"] = action
        report["model_files_restored"] = action == "restored"
        cleanup_previous_files(MODEL_PATH, MODEL_METADATA_PATH, report)
    except Exception as restore_exc:
        report["model_files_restored"] = False
        report["model_files_action"] = "restore_failed"
        report["restore_error"] = f"{type(restore_exc).__name__}: {restore_exc}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--labelset", type=Path, default=LABELSET_PATH)
    parser.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--no-promote", action="store_true", help="avalia e registra o relatório, mas não promove")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--simulate-reviews", type=int, default=0, help="DEMO: devolve N linhas do dataset como revisões"
    )
    args = parser.parse_args(argv)

    from src.ml.preprocessing.dataset import load_processed
    from src.ml.training.embeddings import SentenceEmbedder

    base = load_processed()
    labelset = load_labelset(args.labelset, valid_labels=sorted(base["label"].unique()))
    simulated = args.simulate_reviews > 0
    if simulated:
        base, labelset = simulate_labelset(base, args.simulate_reviews)
    report, candidate = run_retrain(base, labelset, lambda s: SentenceEmbedder().transform(s), args.model, simulated)
    if candidate is not None:
        candidate["sample"] = pd.DataFrame({TEXT_COLUMN: ["sample ticket text"]})
    files = write_reports(report, args.out_dir)
    promote = report["status"] == "evaluated" and report["decision"]["promote"] and not args.no_promote
    ids = {"run_id": None, "version": None}
    if not args.no_mlflow:
        existed = {}

        def write_files(version, run_id):
            existed.update({path: path.exists() for path in (MODEL_PATH, MODEL_METADATA_PATH)})
            promote_files(candidate, report, MODEL_PATH, MODEL_METADATA_PATH, version, run_id)
            report["model_files_written"] = True

        try:
            ids = log_to_mlflow(report, files, candidate, register=promote, on_registered=write_files)
        except Exception as exc:  # never report a promotion that did not finish
            if not promote:
                raise
            failure = exc if isinstance(exc, MlflowPromotionError) else MlflowPromotionError(exc, None, None, False)
            report["promotion_error"] = str(failure)
            report["promoted"] = failure.alias_set  # the alias really moved only if it was written
            report["champion_alias_set"] = failure.alias_set
            report["mlflow"] = {"run_id": failure.run_id, "version": failure.version}
            if not failure.alias_set and existed:  # alias not moved: the API must keep serving the old champion
                _rollback_files(report, existed)
            elif failure.alias_set:
                cleanup_previous_files(
                    MODEL_PATH, MODEL_METADATA_PATH, report
                )  # promotion stands; backups are not needed
            write_reports(report, args.out_dir)
            print(render_markdown(report))
            print(f"Promoção NÃO concluída: {report['promotion_error']}", file=sys.stderr)
            return 1
        report["mlflow"] = ids
        if promote and ids["version"] is not None:
            report["promoted"] = True  # only after the "champion" alias was written
            cleanup_previous_files(MODEL_PATH, MODEL_METADATA_PATH, report)
    elif promote:
        existed = {path: path.exists() for path in (MODEL_PATH, MODEL_METADATA_PATH)}
        try:
            promote_files(candidate, report, MODEL_PATH, MODEL_METADATA_PATH, None, None)
        except Exception as exc:  # partial write: put the old champion back
            report["promotion_error"] = f"{type(exc).__name__}: {exc}"
            report["promoted"] = False
            report["champion_alias_set"] = False
            _rollback_files(report, existed)
            write_reports(report, args.out_dir)
            print(render_markdown(report))
            print(f"Promoção NÃO concluída: {report['promotion_error']}", file=sys.stderr)
            return 1
        report["promoted"] = True
        cleanup_previous_files(MODEL_PATH, MODEL_METADATA_PATH, report)
    write_reports(report, args.out_dir)
    print(render_markdown(report))
    print(f"Relatório: {files[0]}" + (f" · MLflow run {ids['run_id']}" if ids["run_id"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
