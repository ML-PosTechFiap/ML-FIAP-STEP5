"""Model card and data card: every number comes from a versioned artifact; deterministic; no PII; checked in CI."""

from __future__ import annotations

import re
import subprocess
import sys

from scripts.generate_model_card import stale_cards
from src.config import ROOT
from src.guardrails.pii import mask_pii
from src.ml.reporting.model_card import (
    DATA_CARD,
    MODEL_CARD,
    Artifacts,
    interval,
    num,
    pct,
    render_all,
    render_data_card,
    render_model_card,
)

ARTIFACTS = Artifacts.load()


def test_committed_cards_match_the_artifacts() -> None:
    assert stale_cards(render_all(ARTIFACTS)) == []


def test_two_renders_are_byte_identical() -> None:
    first, second = render_all(Artifacts.load()), render_all(Artifacts.load())
    assert {p: t.encode() for p, t in first.items()} == {p: t.encode() for p, t in second.items()}


def test_model_card_numbers_come_from_the_artifacts() -> None:
    card = render_model_card(ARTIFACTS)
    champion = ARTIFACTS.classifier["champion"]["evaluation"]
    old = ARTIFACTS.classifier["old_split_champion"]["evaluation"]
    for part in ("leak_free", "hard_subset", "external"):
        assert interval(champion[part]["f1_macro"]) in card
        assert interval(champion[part]["accuracy"]) in card
    assert num(old["old_split"]["f1_macro"]["value"]) in card  # the inflated 0,6658
    assert num(champion["external"]["f1_macro"]["value"]) in card
    for kpi in ARTIFACTS.quality["kpis"]:
        if kpi["value"] is not None:
            assert num(kpi["value"]) in card
    assert num(ARTIFACTS.quality["config"]["relevance_threshold"], 2) in card


def test_model_card_has_the_honest_limitations() -> None:
    card = render_model_card(ARTIFACTS)
    assert "era vazamento" in card
    assert "Generalização externa fraca" in card
    assert "Uso previsto" in card and "Fora de escopo" in card


def test_every_decimal_in_the_cards_is_traceable() -> None:
    """Each x,yyyy number printed is an artifact value; each percentage is a share of an artifact."""
    raw = "".join(
        (ROOT / "tests/fixtures" / name).read_text(encoding="utf-8")
        for name in ("classifier_report.sample.json", "quality_report.sample.json")
    )
    artifact_values = {float(v) for v in re.findall(r"\d+\.\d+", raw)}
    allowed = {num(v, 4) for v in artifact_values} | {num(v, 2) for v in artifact_values}
    allowed |= {num(v, 1) for v in artifact_values}
    shares = {pct(row["share"]) for row in ARTIFACTS.classifier["near_duplicates"]}
    shares.add(pct(ARTIFACTS.classifier["split"]["largest_share"]))
    for text in (render_model_card(ARTIFACTS), render_data_card(ARTIFACTS)):
        for percentage in re.findall(r"\d+,\d%", text):
            assert percentage in shares, percentage
        for token in re.findall(r"\d+,\d+", re.sub(r"\d+,\d%", "", text)):
            assert token in allowed, token


def test_data_card_reports_the_split_and_groups() -> None:
    card = render_data_card(ARTIFACTS)
    split = ARTIFACTS.classifier["split"]
    assert f"**{split['groups_crossing_train_test']}**" in card
    assert str(split["groups"]) in card and str(split["largest_group"]) in card
    assert "CC BY-NC 4.0" in card


def test_cards_contain_no_personal_data() -> None:
    for path, text in render_all(ARTIFACTS).items():
        masked = mask_pii(text.replace("`", " "))
        assert masked.found == [], f"{path.name}: {masked.found}"
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
        assert not re.search(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", text)


def test_check_flag_detects_divergence(tmp_path, monkeypatch) -> None:
    rendered = render_all(ARTIFACTS)
    altered = {tmp_path / MODEL_CARD.name: rendered[MODEL_CARD] + "x", tmp_path / DATA_CARD.name: rendered[DATA_CARD]}
    (tmp_path / DATA_CARD.name).write_text(rendered[DATA_CARD], encoding="utf-8")
    (tmp_path / MODEL_CARD.name).write_text(rendered[MODEL_CARD], encoding="utf-8")
    assert stale_cards({tmp_path / DATA_CARD.name: rendered[DATA_CARD]}) == []
    assert stale_cards(altered) == [tmp_path / MODEL_CARD.name]


def test_cli_check_passes_on_committed_cards() -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_model_card.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr


def test_ci_runs_the_artifact_gate_and_links_exist() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/artifact_gate.sh" in ci
    gate = (ROOT / "scripts" / "artifact_gate.sh").read_text(encoding="utf-8")
    assert "generate_model_card.py --check" in gate and "latency_budget --check" in gate
    for doc in ("docs/entrega-pos.md", "README.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "model-card.md" in text and "data-card.md" in text


def test_provenance_is_in_both_cards_and_matches_the_artifacts() -> None:
    for text in render_all(ARTIFACTS).values():
        assert "execução real de " + ARTIFACTS.classifier["generated_at"] in text
        assert "não regenerados por este PR" in text
        assert f"is_sample={str(ARTIFACTS.quality['is_sample']).lower()}" in text
        assert ARTIFACTS.quality["generated_at"] in text
        assert "amostras" not in text and "regenere os cards" not in text


def test_headline_numbers_agree_with_the_readme() -> None:
    """The cards and the README ("Avaliação honesta") must not drift apart (README prints 3 decimals)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    champion = ARTIFACTS.classifier["champion"]["evaluation"]
    old = ARTIFACTS.classifier["old_split_champion"]["evaluation"]
    for value in (
        champion["leak_free"]["f1_macro"]["value"],  # 0,2812
        champion["external"]["f1_macro"]["value"],  # 0,1633
        old["old_split"]["f1_macro"]["value"],  # 0,6658
    ):
        assert num(value, 3) in readme, num(value, 3)
