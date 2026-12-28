"""Re-label loop: versioned label set, leak-free retrain, significance gate, promotion. Offline, synthetic data."""

import json
import os
import stat
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import train_test_split

from src.ml.preprocessing.text import clean_text
from src.ml.relabel import retrain as rt
from src.ml.relabel.labelset import (
    LabelSet,
    ReviewError,
    append_review,
    import_queue_reviews,
    load_labelset,
    normalize_text,
)
from src.ml.training.dedup import leakage_check, similarity_groups

LABELS = ["IT Support", "Billing and Payments", "Customer Service"]
FIXED = datetime(2026, 1, 1, tzinfo=UTC)
NOISE = [f"zz{chr(97 + i)}{chr(97 + j)}" for i in range(14) for j in range(14)]


def make_base(templates=40, copies=6, seed=0) -> pd.DataFrame:
    """Templated tickets: `copies` near-duplicates per template (one noise word differs), a vocabulary per label."""
    rng = np.random.default_rng(seed)
    vocab = {label: [f"{label.split()[0].lower()}word{i}" for i in range(30)] for label in LABELS}
    rows = []
    for t in range(templates):
        label = LABELS[t % 3]
        body = " ".join(rng.choice(vocab[label], 8, replace=False))
        for c in range(copies):
            text = f"{body} {NOISE[(t * copies + c) % len(NOISE)]}"
            rows.append({"text": text, "clean_text": clean_text(text), "label": label})
    return pd.DataFrame(rows)


def embed(texts) -> np.ndarray:
    return HashingVectorizer(n_features=256, norm="l2", alternate_sign=False).transform(list(texts)).toarray()


def review(text, label, reviewer="ana", rid=None) -> dict:
    return {"id": rid or normalize_text(text)[:16], "text": text, "label": label, "reviewer": reviewer}


FAST = {"requests": 6, "warmup": 2, "rounds": 1}


# --- label set ---------------------------------------------------------------------------------------------------


def test_review_is_masked_validated_private_and_versioned(tmp_path):
    path = tmp_path / "labels" / "relabels.jsonl"
    record = append_review(
        path, "Printer broken, call me maria.souza@example.com 192.168.0.10", "IT Support", "ana", LABELS, now=FIXED
    )
    assert "maria.souza" not in record["text"] and "192.168" not in record["text"]
    assert "maria.souza" not in path.read_text(encoding="utf-8")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    for bad in (("short", "IT Support", "ana"), ("a long enough ticket text", "Unknown", "ana"),
                ("a long enough ticket text", "IT Support", " ")):  # fmt: skip
        with pytest.raises(ReviewError):
            append_review(path, *bad, valid_labels=LABELS)
    assert len(load_labelset(path)) == 1


def test_latest_review_wins_and_version_follows_content_not_order(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path, order in ((a, ["first", "second"]), (b, ["second", "first"])):
        for name in order:
            text = f"the {name} ticket about a broken router"
            append_review(path, text, "IT Support", "ana", LABELS, now=FIXED)
    assert load_labelset(a).version == load_labelset(b).version != "ls1-empty"
    append_review(a, "the first ticket about a broken router", "Customer Service", "bia", LABELS, now=FIXED)
    updated = load_labelset(a)
    assert len(updated) == 2 and updated.label_counts() == {"Customer Service": 1, "IT Support": 1}
    assert updated.version != load_labelset(b).version
    assert load_labelset(tmp_path / "missing.jsonl").version == "ls1-empty"


def test_bad_lines_and_foreign_labels_are_counted_not_loaded(tmp_path):
    path = tmp_path / "r.jsonl"
    append_review(path, "a perfectly fine ticket text", "IT Support", "ana", LABELS, now=FIXED)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('not json\n{"id": "x", "text": "t", "label": "Other"}\n')
    loaded = load_labelset(path, valid_labels=LABELS)
    assert len(loaded) == 1 and loaded.skipped_lines == 2


def test_import_from_failure_queue(tmp_path):
    queue = {"groups": [{"group_id": "g1", "question_masked": "my invoice shows a double charge"},
                        {"group_id": "g2", "question_masked": None}]}  # fmt: skip
    reviews = [{"group_id": "g1", "label": "Billing and Payments", "reviewer": "ana"},
               {"group_id": "g2", "label": "IT Support", "reviewer": "ana"},
               {"group_id": "nope", "label": "IT Support", "reviewer": "ana"},
               {"group_id": "g1", "label": "Invalid", "reviewer": "ana"}]  # fmt: skip
    result = import_queue_reviews(queue, reviews, tmp_path / "r.jsonl", LABELS, now=FIXED)
    assert result == {"stored": 1, "group_without_text": 1, "unknown_group": 1, "invalid": 1}


# --- dataset + reviews ---------------------------------------------------------------------------------------------


def test_augmented_dataset_separates_corrections_confirmations_and_new_rows():
    base = make_base()
    same_label, other = base.iloc[0], base.iloc[1]
    new_label = next(label for label in LABELS if label != other["label"])
    labelset = LabelSet([
        review(same_label["text"], same_label["label"], rid="1"),
        review(other["text"], new_label, rid="2"),
        review("a brand new ticket about a lost parcel", "Customer Service", rid="3"),
        review("tiny", "IT Support", rid="4"),
    ])  # fmt: skip
    frame, info = rt.build_augmented(base, labelset)
    assert info == {
        "reviews": 4,
        "new_rows": 1,
        "corrected_base_rows": 1,
        "confirmed_base_rows": 1,
        "dropped_too_short": 1,
    }
    assert len(frame) == len(base) + 1
    corrected = frame[frame["source"] == "base_corrected"].iloc[0]
    assert corrected["label"] == new_label and corrected["label_original"] == other["label"]
    assert frame[frame["source"] == "review"]["label_original"].isna().all()


# --- the leakage test ----------------------------------------------------------------------------------------------


def test_reviews_never_leak_into_test_through_near_duplicates():
    base = make_base()
    # 30 reviews, each a near-duplicate of a different dataset ticket (one noise word swapped) with its true label
    picks = base.iloc[::8].head(30)
    texts = [row.text.rsplit(" ", 1)[0] + " zzzz" for row in picks.itertuples()]
    labelset = LabelSet(
        [review(t, label, rid=str(i)) for i, (t, label) in enumerate(zip(texts, picks["label"], strict=True))]
    )
    frame, _ = rt.build_augmented(base, labelset)
    split = rt.make_split(frame, embed)
    groups, train, test = split["groups"], split["train"], split["test"]
    assert split["crossing"] == 0 and split["shared_text"] == 0
    assert leakage_check(groups, train, test) == 0
    reviewed = np.flatnonzero((frame["source"] == "review").to_numpy())
    test_set = set(test)
    for row in reviewed:  # a review and every near-duplicate of it are on the same side
        side = row in test_set
        assert all((other in test_set) == side for other in np.flatnonzero(groups == groups[row]))
    # control: the same data split at random (what concatenating reviews naively does) DOES leak
    naive_train, naive_test = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=1)
    assert (
        leakage_check(similarity_groups(embed(frame["clean_text"]), frame["clean_text"]), naive_train, naive_test) > 0
    )


# --- end to end ------------------------------------------------------------------------------------------------------


def _embed_must_not_run(_texts):
    raise AssertionError("no reviews: nothing may be embedded or trained")


def test_without_reviews_the_run_is_skipped_and_touches_nothing(tmp_path, monkeypatch):
    report, candidate = rt.run_retrain(make_base(), LabelSet(), _embed_must_not_run)
    assert candidate is None
    assert report["status"] == "skipped" and report["reason"] == "no_reviews" and report["promoted"] is False
    assert "no_reviews" in rt.render_markdown(report) or "no_reviews" in rt.render_markdown(report).replace("_", "_")
    # the CLI on an absent label file writes the report and no model
    monkeypatch.setattr("src.ml.preprocessing.dataset.load_processed", lambda: make_base())
    model_path = tmp_path / "triage_model.joblib"
    monkeypatch.setattr(rt, "MODEL_PATH", model_path)
    assert rt.main(["--labelset", str(tmp_path / "none.jsonl"), "--out-dir", str(tmp_path), "--no-mlflow"]) == 0
    saved = json.loads((tmp_path / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["status"] == "skipped" and not model_path.exists()


@pytest.fixture(scope="module")
def evaluated():
    base, labelset = rt.simulate_labelset(make_base(templates=60, copies=6), 120)
    return base, labelset, *rt.run_retrain(base, labelset, embed, resamples=60, latency=FAST, simulated=True)


def test_simulation_hands_back_true_labels_and_removes_them_from_the_base():
    full = make_base()
    rest, labelset = rt.simulate_labelset(full, 30)
    assert len(rest) == len(full) - 30 and len(labelset) == 30
    truth = dict(zip(full["text"], full["label"], strict=True))
    assert all(truth[r["text"]] == r["label"] for r in labelset.records)


def test_report_shape_split_and_no_leak(evaluated):
    _, labelset, report, candidate = evaluated
    assert report["status"] == "evaluated" and report["simulated"] is True and candidate is not None
    assert report["split"]["groups_crossing_train_test"] == 0 and report["split"]["texts_shared_train_test"] == 0
    assert report["split"]["n_train_current"] < report["split"]["n_train"]  # the current model never saw the new rows
    assert report["labelset"]["version"] == labelset.version and report["labelset"]["reviews_in_train"] > 0
    for arm in ("current", "candidate"):
        value = report[arm]["f1_macro"]
        assert report[arm]["unit"] == "group" and value["low"] <= value["value"] <= value["high"]
    delta = report["delta_f1_macro"]
    assert delta["unit"] == "group" and delta["low"] <= delta["high"]
    assert set(report["latency_triage"]) == {"current", "candidate"}


def test_simulation_never_promotes(evaluated):
    report = evaluated[2]
    assert report["decision"]["promote"] is False and "not_simulated" in report["decision"]["failed"]


def test_report_digest_is_reproducible_and_ignores_latency(evaluated):
    base, labelset, first, _ = evaluated
    second, _ = rt.run_retrain(base, labelset, embed, resamples=60, latency={**FAST, "requests": 4}, simulated=True)
    assert second["digest"] == first["digest"] and second["delta_f1_macro"] == first["delta_f1_macro"]


# --- gate ------------------------------------------------------------------------------------------------------------


def _decide(**over):
    args = {
        "reviews_in_train": 10, "delta": {"low": 0.01}, "technical_current": 0.7, "technical_candidate": 0.7,
        "cv_f1_current": 0.27, "cv_f1_candidate": 0.28,
        "p95_current": 2.0, "p95_candidate": 2.5, "simulated": False,
    }  # fmt: skip
    return rt.decide(**{**args, **over})


def test_gate_promotes_only_when_everything_holds():
    assert _decide()["promote"] is True
    assert _decide(delta={"low": -0.001})["failed"] == ["f1_gain_significant"]  # positive point, interval crosses 0
    assert _decide(delta={"low": 0.0})["promote"] is False
    assert _decide(cv_f1_candidate=0.26)["failed"] == ["cv_f1_not_lower"]  # test gain the dev data does not see
    assert _decide(reviews_in_train=0)["failed"] == ["reviews_in_train"]
    assert _decide(technical_candidate=0.69)["failed"] == ["technical_accuracy_not_lower"]
    assert _decide(p95_candidate=4.5)["failed"] == ["latency_p95_not_doubled"]
    assert _decide(p95_current=0.3, p95_candidate=1.2)["promote"] is True  # inside the timer-noise slack
    assert _decide(simulated=True)["failed"] == ["not_simulated"]


def test_paired_bootstrap_detects_a_real_gain_and_a_tie():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(150), 4)
    truth = rng.choice(LABELS, len(groups))
    noisy = np.where(rng.random(len(groups)) < 0.5, truth, rng.choice(LABELS, len(groups)))
    better = np.where(rng.random(len(groups)) < 0.9, truth, rng.choice(LABELS, len(groups)))
    tie = rt.paired_group_bootstrap(truth, noisy, noisy, LABELS, groups, 200)
    assert tie["value"] == tie["low"] == tie["high"] == 0.0
    gain = rt.paired_group_bootstrap(truth, noisy, better, LABELS, groups, 200)
    assert gain["low"] > 0 and gain["share_of_resamples_above_zero"] > 0.99
    assert gain == rt.paired_group_bootstrap(truth, noisy, better, LABELS, groups, 200)  # fixed seed


# --- promotion and MLflow -----------------------------------------------------------------------------------------


def test_promotion_writes_the_model_and_keeps_the_previous_one(evaluated, tmp_path):
    _, _, report, candidate = evaluated
    model_path, meta_path = tmp_path / "triage_model.joblib", tmp_path / "triage_model.json"
    model_path.write_bytes(b"old model")
    meta_path.write_text('{"model_name": "old"}', encoding="utf-8")
    metadata = rt.promote_files(candidate, report, model_path, meta_path, version=7, run_id="abc")
    assert (tmp_path / "triage_model.previous.joblib").read_bytes() == b"old model"
    assert json.loads((tmp_path / "triage_model.previous.json").read_text(encoding="utf-8"))["model_name"] == "old"
    assert metadata["relabel"]["labelset_version"] == report["labelset"]["version"]
    assert metadata["registered_version"] == 7 and metadata["labels"] == sorted(LABELS)
    from src.ml.prediction.predictor import TriagePredictor

    predictor = TriagePredictor.load(model_path)
    assert predictor.predict(make_base().iloc[0]["text"]).category in LABELS


def test_run_and_model_are_registered_in_mlflow(evaluated, tmp_path, monkeypatch):
    import mlflow
    from mlflow.tracking import MlflowClient

    from src.ml.training import train

    monkeypatch.setattr(train, "MLFLOW_DIR", tmp_path / "mlflow")
    monkeypatch.setattr(train, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(train, "MLFLOW_ARTIFACT_ROOT", (tmp_path / "artifacts").as_uri())
    _, _, report, candidate = evaluated
    candidate = {**candidate, "sample": pd.DataFrame({"clean_text": ["printer is broken"]})}
    files = rt.write_reports(report, tmp_path / "out")
    order = []

    def files_first(version, run_id):
        try:
            MlflowClient().get_model_version_by_alias(train.REGISTERED_MODEL, "champion")
            order.append("alias_already_set")
        except Exception:
            order.append("no_alias_yet")

    ids = rt.log_to_mlflow(report, files, candidate, register=True, on_registered=files_first)
    assert order == ["no_alias_yet"]  # the callback (promote_files) ran before the alias existed
    assert ids["version"] == 1 and ids["run_id"]
    client = MlflowClient()
    assert int(client.get_model_version_by_alias(train.REGISTERED_MODEL, "champion").version) == 1
    run = mlflow.get_run(ids["run_id"])
    assert run.data.tags["kind"] == "relabel_retrain" and "f1_gain_low" in run.data.metrics
    names = {a.path for a in client.list_artifacts(ids["run_id"], "relabel")}
    assert names == {"relabel/relabel_retrain.json", "relabel/relabel_retrain.md"}


# --- the command, end to end ------------------------------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    from src.ml.training import embeddings, train

    base = make_base(templates=60, copies=6)
    monkeypatch.setattr("src.ml.preprocessing.dataset.load_processed", lambda: base)

    class FakeEmbedder:
        def transform(self, texts):
            return embed(texts)

    monkeypatch.setattr(embeddings, "SentenceEmbedder", FakeEmbedder)
    monkeypatch.setattr(rt, "MODEL_PATH", tmp_path / "model" / "triage_model.joblib")
    monkeypatch.setattr(rt, "MODEL_METADATA_PATH", tmp_path / "model" / "triage_model.json")
    monkeypatch.setattr(rt, "LATENCY_REQUESTS", 6)
    monkeypatch.setattr(train, "MLFLOW_DIR", tmp_path / "mlflow")
    monkeypatch.setattr(train, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(train, "MLFLOW_ARTIFACT_ROOT", (tmp_path / "artifacts").as_uri())
    monkeypatch.setattr(
        rt, "measure_latency", lambda *a, **k: {m: {"p50_ms": 1.0, "p95_ms": 1.0} for m in ("current", "candidate")}
    )
    labels = tmp_path / "relabels.jsonl"
    for i, row in enumerate(base.iloc[::9].head(20).itertuples()):
        append_review(labels, f"{row.text} extra{i} words here", row.label, "ana", LABELS, now=FIXED)
    return tmp_path, labels


def _args(tmp_path, labels, *extra):
    return ["--labelset", str(labels), "--out-dir", str(tmp_path / "out"), *extra]


def test_command_promotes_when_the_gate_passes(cli, monkeypatch):
    tmp_path, labels = cli
    monkeypatch.setattr(rt, "decide", lambda **_: {"promote": True, "checks": {"forced": True}, "failed": []})
    assert rt.main(_args(tmp_path, labels)) == 0
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is True and saved["mlflow"]["version"] == 1
    metadata = json.loads((tmp_path / "model" / "triage_model.json").read_text(encoding="utf-8"))
    assert metadata["registered_version"] == 1 and metadata["relabel"]["report_digest"] == saved["digest"]
    assert (tmp_path / "model" / "triage_model.joblib").exists()


def _force_promotion(monkeypatch):
    monkeypatch.setattr(rt, "decide", lambda **_: {"promote": True, "checks": {"forced": True}, "failed": []})


def test_failed_alias_write_restores_the_old_champion_and_keeps_mlflow_unpromoted(cli, monkeypatch):
    import mlflow
    from mlflow.tracking import MlflowClient

    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "triage_model.joblib").write_bytes(b"old-model")
    (model_dir / "triage_model.json").write_text('{"registered_version": 0}', encoding="utf-8")

    def broken_alias(self, *args, **kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(MlflowClient, "set_registered_model_alias", broken_alias)
    assert rt.main(_args(tmp_path, labels)) == 1
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is False and saved["champion_alias_set"] is False
    assert "registry unavailable" in saved["promotion_error"] and saved["model_files_restored"] is True
    assert (model_dir / "triage_model.joblib").read_bytes() == b"old-model"  # the API keeps the old champion
    assert json.loads((model_dir / "triage_model.json").read_text(encoding="utf-8")) == {"registered_version": 0}
    run_id = saved["mlflow"]["run_id"]
    assert run_id and saved["mlflow"]["version"] == 1  # run id survives the failure path
    run = mlflow.get_run(run_id)
    assert run.data.tags["promoted"] == "False" and run.data.metrics["promoted"] == 0.0
    markdown = (tmp_path / "out" / "relabel_retrain.md").read_text(encoding="utf-8")
    assert "Promoção NÃO concluída" in markdown and "registry unavailable" in markdown


def test_failed_alias_without_a_previous_champion_removes_the_new_files(cli, monkeypatch):
    from mlflow.tracking import MlflowClient

    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    monkeypatch.setattr(MlflowClient, "set_registered_model_alias", lambda *a, **k: 1 / 0)
    assert rt.main(_args(tmp_path, labels)) == 1
    assert not (tmp_path / "model" / "triage_model.joblib").exists()
    assert not (tmp_path / "model" / "triage_model.json").exists()
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["model_files_restored"] is False and saved["model_files_action"] == "removed_new_files"
    assert not list((tmp_path / "model").glob("*.previous.*"))


def test_restore_reports_what_was_really_done(tmp_path):
    model, meta = tmp_path / "m.joblib", tmp_path / "m.json"
    assert rt.restore_champion_files(model, meta, {model: False, meta: False}) == "nothing_to_restore"
    model.write_bytes(b"new")
    assert rt.restore_champion_files(model, meta, {model: False, meta: False}) == "removed_new_files"
    model.write_bytes(b"new")
    (tmp_path / "m.previous.joblib").write_bytes(b"old")
    assert rt.restore_champion_files(model, meta, {model: True, meta: False}) == "restored"
    assert model.read_bytes() == b"old"


def _old_champion(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "triage_model.joblib").write_bytes(b"old-model")
    (model_dir / "triage_model.json").write_text('{"registered_version": 0}', encoding="utf-8")
    return model_dir


def test_backups_are_cleaned_after_success_and_only_inside_the_model_dir(cli, monkeypatch):
    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = _old_champion(tmp_path)
    (model_dir / "other.previous.joblib").write_bytes(b"keep")  # not ours
    outside = tmp_path / "triage_model.previous.joblib"
    outside.write_bytes(b"keep")
    assert rt.main(_args(tmp_path, labels)) == 0
    assert not (model_dir / "triage_model.previous.joblib").exists()
    assert not (model_dir / "triage_model.previous.json").exists()
    assert (model_dir / "other.previous.joblib").exists() and outside.exists()


def test_backups_are_cleaned_after_a_rollback(cli, monkeypatch):
    from mlflow.tracking import MlflowClient

    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = _old_champion(tmp_path)
    monkeypatch.setattr(MlflowClient, "set_registered_model_alias", lambda *a, **k: 1 / 0)
    assert rt.main(_args(tmp_path, labels)) == 1
    assert (model_dir / "triage_model.joblib").read_bytes() == b"old-model"
    assert not list(model_dir.glob("*.previous.*"))


def test_cleanup_failure_does_not_undo_the_promotion(cli, monkeypatch):
    from pathlib import Path

    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    _old_champion(tmp_path)

    def denied(self, missing_ok=False):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "unlink", denied)
    assert rt.main(_args(tmp_path, labels)) == 0
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is True and "denied" in saved["cleanup_error"]


def _broken_dump(monkeypatch):
    def broken_dump(obj, path, *a, **k):
        with open(path, "wb") as handle:
            handle.write(b"half-written")
        raise OSError("disk full")

    monkeypatch.setattr(rt.joblib, "dump", broken_dump)


def test_no_mlflow_success_promotes_and_cleans_backups(cli, monkeypatch):
    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = _old_champion(tmp_path)
    assert rt.main(_args(tmp_path, labels, "--no-mlflow")) == 0
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is True and (model_dir / "triage_model.joblib").read_bytes() != b"old-model"
    assert not list(model_dir.glob("*.previous.*"))


def test_no_mlflow_failed_write_rolls_back_the_old_champion(cli, monkeypatch):
    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = _old_champion(tmp_path)
    _broken_dump(monkeypatch)
    assert rt.main(_args(tmp_path, labels, "--no-mlflow")) == 1
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is False and "disk full" in saved["promotion_error"]
    assert saved["model_files_restored"] is True and saved["model_files_action"] == "restored"
    assert (model_dir / "triage_model.joblib").read_bytes() == b"old-model"
    assert json.loads((model_dir / "triage_model.json").read_text(encoding="utf-8")) == {"registered_version": 0}
    assert not list(model_dir.glob("*.previous.*"))


def test_no_mlflow_failed_write_without_champion_removes_new_files(cli, monkeypatch):
    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    _broken_dump(monkeypatch)
    assert rt.main(_args(tmp_path, labels, "--no-mlflow")) == 1
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["model_files_restored"] is False and saved["model_files_action"] == "removed_new_files"
    assert not list((tmp_path / "model").glob("*"))


def test_failed_version_tag_after_the_alias_reports_the_champion_as_moved(cli, monkeypatch):
    import mlflow
    from mlflow.tracking import MlflowClient

    tmp_path, labels = cli
    _force_promotion(monkeypatch)

    def broken_tag(self, *args, **kwargs):
        raise RuntimeError("tag store down")

    monkeypatch.setattr(MlflowClient, "set_model_version_tag", broken_tag)
    assert rt.main(_args(tmp_path, labels)) == 1
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is True and saved["champion_alias_set"] is True
    assert "tag store down" in saved["promotion_error"] and "model_files_restored" not in saved
    assert (tmp_path / "model" / "triage_model.joblib").exists()  # new champion stays in place
    assert mlflow.get_run(saved["mlflow"]["run_id"]).data.tags["promoted"] == "True"
    markdown = (tmp_path / "out" / "relabel_retrain.md").read_text(encoding="utf-8")
    assert "JÁ foi movido" in markdown


def test_command_keeps_the_champion_when_the_gain_is_not_significant(cli, monkeypatch):
    tmp_path, labels = cli
    tie = {"value": 0.0, "low": -0.02, "high": 0.02, "share_of_resamples_above_zero": 0.5, "unit": "group"}
    monkeypatch.setattr(rt, "paired_group_bootstrap", lambda *a, **k: tie)
    assert rt.main(_args(tmp_path, labels)) == 0
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is False and "f1_gain_significant" in saved["decision"]["failed"]
    assert not (tmp_path / "model").exists() and "mlflow" in saved  # run logged, model untouched


def test_no_promote_flag_evaluates_without_touching_the_model(cli, monkeypatch):
    tmp_path, labels = cli
    monkeypatch.setattr(rt, "decide", lambda **_: {"promote": True, "checks": {"forced": True}, "failed": []})
    assert rt.main(_args(tmp_path, labels, "--no-promote", "--no-mlflow")) == 0
    assert not (tmp_path / "model").exists()


# --- review fixes -----------------------------------------------------------------------------------------------------


def test_duplicated_clean_text_corrects_every_copy():
    base = make_base()
    base = pd.concat([base, base.iloc[[0, 0]]], ignore_index=True)  # the same text three times
    target = base["clean_text"].iloc[0]
    new = next(label for label in LABELS if label != base["label"].iloc[0])
    frame, info = rt.build_augmented(base, LabelSet([review(base["text"].iloc[0], new)]))
    same = frame[frame["clean_text"] == target]
    assert len(same) == 3 and set(same["label"]) == {new} and set(same["source"]) == {"base_corrected"}
    assert info["corrected_base_rows"] >= 1


def test_labels_change_the_dataset_digest():
    base = make_base()
    other = base.copy()
    other.loc[0, "label"] = next(label for label in LABELS if label != base["label"].iloc[0])
    assert rt._hash_texts(base["clean_text"], base["label"]) != rt._hash_texts(other["clean_text"], other["label"])


def test_private_file_is_chmoded_before_writing_and_loose_mode_warns(tmp_path, caplog):
    path = tmp_path / "relabels.jsonl"
    path.write_text("")
    os.chmod(path, 0o644)  # pre-existing loose file
    append_review(path, "Printer broken in the second floor office", "IT Support", "ana", LABELS, now=FIXED)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    os.chmod(path, 0o644)
    with caplog.at_level("WARNING"):
        load_labelset(path, LABELS)
    assert "0600" in caplog.text


def test_restore_failure_is_reported_and_keeps_the_backups(cli, monkeypatch):
    """LOW do PR #55: o ramo restore_failed grava o erro, não afirma restauração e exit code 1."""
    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = _old_champion(tmp_path)
    _broken_dump(monkeypatch)

    def broken_restore(*args, **kwargs):
        raise OSError("restore denied")

    monkeypatch.setattr(rt, "restore_champion_files", broken_restore)
    assert rt.main(_args(tmp_path, labels, "--no-mlflow")) == 1
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved["promoted"] is False and "disk full" in saved["promotion_error"]
    assert saved["model_files_restored"] is False and saved["model_files_action"] == "restore_failed"
    assert saved["restore_error"] == "OSError: restore denied"
    assert list(model_dir.glob("*.previous.*"))  # backups kept: the operator can restore by hand


def test_promotion_without_a_registered_version_is_not_reported_as_promoted(cli, monkeypatch):
    """LOW do PR #55: sem ids["version"] não há alias; promoted não vira True nem se limpam os backups."""
    tmp_path, labels = cli
    _force_promotion(monkeypatch)
    model_dir = _old_champion(tmp_path)
    monkeypatch.setattr(rt, "log_to_mlflow", lambda *a, **k: {"run_id": "run-1", "version": None})
    assert rt.main(_args(tmp_path, labels)) == 0
    saved = json.loads((tmp_path / "out" / "relabel_retrain.json").read_text(encoding="utf-8"))
    assert saved.get("promoted") is not True
    assert saved["mlflow"] == {"run_id": "run-1", "version": None}
    assert (model_dir / "triage_model.joblib").read_bytes() == b"old-model"  # on_registered never ran
