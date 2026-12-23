"""The presentation page (/demo): React build served with a strict CSP, hashed assets only, drift summary/reports."""

import json
import re
from pathlib import Path

import pytest

from api.routes import demo


@pytest.fixture
def dist_dir(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(
        '<!doctype html><script type="module" src="/demo/assets/index-abc123.js"></script>', encoding="utf-8"
    )
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "assets" / "index-abc123.css").write_text("body{}", encoding="utf-8")
    (tmp_path / "assets" / "inter-latin-wght-normal-B-_oQOMI.woff2").write_bytes(b"wOF2")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    monkeypatch.setattr(demo, "DIST_DIR", tmp_path)
    return tmp_path


def test_root_redirects_to_demo(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/demo"


@pytest.mark.parametrize("path", ["/demo", "/demo/"])
def test_demo_page_has_strict_content_security_policy(client, dist_dir, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'self'" in csp and "connect-src 'self'" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert "frame-ancestors 'none'" in csp and "base-uri 'none'" in csp and "form-action 'none'" in csp
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.skipif(not (demo.DIST_DIR / "index.html").is_file(), reason="front não compilado (npm run build)")
def test_real_build_has_no_inline_script_or_event_handler():
    html = (demo.DIST_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html), "inline <script> would be refused by the CSP"
    assert not re.search(r"\son\w+\s*=", html)


def test_demo_page_explains_how_to_build_when_missing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DIST_DIR", tmp_path / "missing")
    response = client.get("/demo")
    assert response.status_code == 503
    assert "npm run build" in response.text


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("index-abc123.js", "text/javascript"),
        ("index-abc123.css", "text/css"),
        ("inter-latin-wght-normal-B-_oQOMI.woff2", "font/woff2"),
    ],
)
def test_hashed_assets_are_served_with_long_cache(client, dist_dir, name, kind):
    response = client.get(f"/demo/assets/{name}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(kind)
    assert "immutable" in response.headers["cache-control"]


@pytest.mark.parametrize(
    "name",
    [
        "..%2Fsecret.txt",
        "..%2Findex.html",
        "secret.txt",
        "missing-1.js",
        "a.b.js",
        "%2Fetc%2Fpasswd",
        "x.html",
        "a.b.woff2",
        "missing-1.woff2",
    ],
)
def test_only_flat_js_css_and_woff2_assets_are_served(client, dist_dir, name):
    assert client.get(f"/demo/assets/{name}").status_code == 404


def test_demo_routes_stay_out_of_the_openapi_schema(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert not any(path == "/" or path.startswith("/demo") for path in paths)


@pytest.fixture
def evidently_dir(tmp_path, monkeypatch):
    column = {"column": "char_count", "method": "K-S p_value", "score": 0.001, "threshold": 0.05, "drifted": True}
    part = {
        "title": "t",
        "drifted_count": 1,
        "dataset_drift": True,
        "reference_scores": {"accuracy": 0.5, "f1_macro": 0.5},
        "current_scores": {"accuracy": 0.4, "f1_macro": 0.4},
        "columns": [column],
    }
    summary = {"sample_size": 10, "degradations": ["noise"], "main": part, "control": part}
    (tmp_path / "drift_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "drift_report.html").write_text("<html>degraded</html>", encoding="utf-8")
    monkeypatch.setattr(demo, "EVIDENTLY_DIR", tmp_path)
    return tmp_path


def test_drift_summary_keeps_only_what_the_page_shows(client, evidently_dir):
    body = client.get("/demo/drift/summary").json()
    assert body["main"]["drifted_count"] == 1 and body["main"]["total_columns"] == 1
    assert set(body["main"]["columns"][0]) == {"column", "method", "score", "drifted"}
    assert body["reports"] == {"degraded": True, "control": False}


def test_drift_reports_are_served_by_fixed_name(client, evidently_dir):
    response = client.get("/demo/drift/degraded")
    assert response.status_code == 200 and "degraded" in response.text
    # Active HTML: sandboxed into an opaque origin (scripts run, but not with the API's origin) and never framed.
    csp = response.headers["content-security-policy"]
    assert csp.startswith("sandbox allow-scripts") and "allow-same-origin" not in csp
    assert "frame-ancestors 'none'" in csp and response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/demo/drift/control").status_code == 404  # listed, but not generated
    assert client.get("/demo/drift/drift_summary.json").status_code == 404


def test_drift_summary_missing_returns_404(client, tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "EVIDENTLY_DIR", tmp_path)
    response = client.get("/demo/drift/summary")
    assert response.status_code == 404
    assert "generate_drift_report" in response.json()["detail"]


@pytest.mark.parametrize("content", ["{not json", '{"sample_size": 1}', '{"main": [], "control": []}'])
def test_malformed_drift_summary_returns_503_with_hint(client, tmp_path, monkeypatch, content):
    (tmp_path / "drift_summary.json").write_text(content, encoding="utf-8")
    monkeypatch.setattr(demo, "EVIDENTLY_DIR", tmp_path)
    response = client.get("/demo/drift/summary")
    assert response.status_code == 503
    assert "generate_drift_report" in response.json()["detail"]


# --- /demo/quality: read-only view of artifacts/quality -------------------------------------------------------------

FIXTURE = Path(__file__).parents[1] / "fixtures" / "quality_report.sample.json"


@pytest.fixture
def quality_dir(tmp_path, monkeypatch):
    folder = tmp_path / "quality"
    folder.mkdir()
    (tmp_path / "outside.json").write_text('{"kpis": [], "failures": []}', encoding="utf-8")
    monkeypatch.setattr(demo, "QUALITY_DIR", folder)
    return folder


def test_quality_missing_report_is_404_with_clear_message(client, quality_dir):
    response = client.get("/demo/quality")
    assert response.status_code == 404
    assert "quality_report" in response.json()["detail"]


def test_quality_serves_report_without_personal_data(client, quality_dir):
    report = json.loads(FIXTURE.read_text(encoding="utf-8"))
    report["failures"][0]["question"] = "Meu e-mail é ana@example.com, CPF 123.456.789-09, tel (11) 91234-5678"
    (quality_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    response = client.get("/demo/quality")
    assert response.status_code == 200
    body = response.json()
    assert body["previous"] is None
    assert [kpi["id"] for kpi in body["report"]["kpis"]] == [kpi["id"] for kpi in report["kpis"]]
    text = response.text
    assert "ana@example.com" not in text and "123.456.789-09" not in text and "91234-5678" not in text
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)


def test_quality_includes_previous_when_present(client, quality_dir):
    (quality_dir / "report.json").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    (quality_dir / "previous.json").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    body = client.get("/demo/quality").json()
    assert body["previous"]["schema_version"] == body["report"]["schema_version"]


def test_quality_invalid_json_is_503_and_bad_previous_is_ignored(client, quality_dir):
    (quality_dir / "report.json").write_text("{not json", encoding="utf-8")
    response = client.get("/demo/quality")
    assert response.status_code == 503
    assert "quality_report" not in response.json()["detail"]  # the 404 hint is not glued onto the 503
    (quality_dir / "report.json").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    (quality_dir / "previous.json").write_text("[]", encoding="utf-8")
    assert client.get("/demo/quality").json()["previous"] is None


def _broken(mutate):
    report = json.loads(FIXTURE.read_text(encoding="utf-8"))
    mutate(report)
    return report


BROKEN_REPORTS = {
    "no schema_version": lambda r: r.pop("schema_version"),
    "no threshold_sweep": lambda r: r.pop("threshold_sweep"),
    "no inputs": lambda r: r.pop("inputs"),
    "no generated_at": lambda r: r.pop("generated_at"),
    "sweep rows not a list": lambda r: r["threshold_sweep"].update(rows="x"),
    "kpi value is text": lambda r: r["kpis"][0].update(value="alto"),
    "kpi status unknown": lambda r: r["kpis"][0].update(status="maybe"),
    "kpi without label": lambda r: r["kpis"][0].pop("label"),
    "input without sha256": lambda r: r["inputs"][0].pop("sha256"),
    "failure without question": lambda r: r["failures"][0].pop("question"),
    "failure page is text": lambda r: r["failures"][0].update(expected_page="5"),
}


@pytest.mark.parametrize("name", BROKEN_REPORTS)
def test_quality_report_missing_part_of_the_schema_is_503(client, quality_dir, name):
    report = _broken(BROKEN_REPORTS[name])
    (quality_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    assert client.get("/demo/quality").status_code == 503


@pytest.mark.parametrize("name", BROKEN_REPORTS)
def test_quality_previous_with_broken_schema_is_left_out_and_logged(client, quality_dir, caplog, name):
    (quality_dir / "report.json").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    (quality_dir / "previous.json").write_text(json.dumps(_broken(BROKEN_REPORTS[name])), encoding="utf-8")
    with caplog.at_level("WARNING", logger=demo.__name__):
        response = client.get("/demo/quality")
    assert response.status_code == 200 and response.json()["previous"] is None
    assert "previous.json ignored" in caplog.text


def test_quality_optional_sections_may_be_absent(client, quality_dir):
    report = _broken(lambda r: [r.pop(key) for key in ("datasets", "followup", "hard_cases", "config", "seed")])
    (quality_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    assert client.get("/demo/quality").status_code == 200


def test_quality_nullable_fields_are_accepted(client, quality_dir):
    def nulls(report):
        report["kpis"][0].update(ci95=None, target=None)
        report["threshold_sweep"]["rows"][0]["correct_refusal"] = None
        report["failures"][0]["expected_page"] = None

    (quality_dir / "report.json").write_text(json.dumps(_broken(nulls)), encoding="utf-8")
    assert client.get("/demo/quality").status_code == 200


def test_quality_hashes_and_ids_are_not_masked_but_free_text_is(client, quality_dir):
    digits = "12345678909"  # looks like a CPF; inside a hash or an id it is only digits
    report = json.loads(FIXTURE.read_text(encoding="utf-8"))
    report["inputs"][0]["sha256"] = f"ab{digits}cd" + "0" * 51
    report["failures"][0]["id"] = f"internal65:{digits}"
    report["failures"][0]["question"] = f"meu CPF é {digits}"
    (quality_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (quality_dir / "previous.json").write_text(json.dumps(report), encoding="utf-8")
    body = client.get("/demo/quality").json()
    for part in (body["report"], body["previous"]):
        assert part["inputs"][0]["sha256"] == report["inputs"][0]["sha256"]
        assert part["failures"][0]["id"] == f"internal65:{digits}"
        assert digits not in part["failures"][0]["question"]


def test_quality_has_safe_headers(client, quality_dir):
    (quality_dir / "report.json").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    response = client.get("/demo/quality")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    (quality_dir / "report.json").unlink()
    missing = client.get("/demo/quality")
    assert missing.status_code == 404 and missing.headers["cache-control"] == "no-store"


def test_quality_takes_no_path_from_the_client(client, quality_dir):
    assert client.get("/demo/quality/../outside.json").status_code in (404, 405)
    assert client.get("/demo/quality?file=../outside.json").status_code == 404


def test_a_generated_report_and_its_rotated_previous_pass_the_endpoint(client, quality_dir):
    """What the generator writes (rotation included) is served with 200 and both files: no null breaks the schema."""
    from src.rag import quality_report as qr

    report = json.loads(FIXTURE.read_text(encoding="utf-8"))
    # the --no-holdout shape: a skipped input must keep string fields
    report["inputs"] = [qr.SKIPPED_HOLDOUT_INPUT if item["name"] == "holdout90" else item for item in report["inputs"]]
    qr.write_report(report, quality_dir)
    qr.write_report({**report, "generated_at": "2031-01-01T00:00:00Z"}, quality_dir)
    response = client.get("/demo/quality")
    assert response.status_code == 200
    body = response.json()
    assert body["report"]["generated_at"] == "2031-01-01T00:00:00Z"
    assert body["previous"]["generated_at"] == report["generated_at"]


# --- /demo/classifier: read-only view of artifacts/quality/classifier.json -------------------------------------------

CLASSIFIER_FIXTURE = Path(__file__).parents[1] / "fixtures" / "classifier_report.sample.json"


def test_classifier_missing_report_is_404_with_clear_message(client, quality_dir):
    response = client.get("/demo/classifier")
    assert response.status_code == 404
    assert "src.ml.training.train" in response.json()["detail"]


def test_classifier_serves_report_and_previous(client, quality_dir):
    text = CLASSIFIER_FIXTURE.read_text(encoding="utf-8")
    (quality_dir / "classifier.json").write_text(text, encoding="utf-8")
    body = client.get("/demo/classifier").json()
    assert body["previous"] is None
    assert body["report"]["champion"]["f1_macro"] > 0 and len(body["report"]["per_class"]) == 10
    (quality_dir / "classifier_previous.json").write_text(text, encoding="utf-8")
    response = client.get("/demo/classifier")
    assert response.json()["previous"]["champion"]["name"] == body["report"]["champion"]["name"]
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("part", ["champion", "candidates", "per_class", "technical"])
def test_classifier_report_missing_part_is_503_and_bad_previous_is_left_out(client, quality_dir, part):
    report = json.loads(CLASSIFIER_FIXTURE.read_text(encoding="utf-8"))
    (quality_dir / "classifier.json").write_text(json.dumps(report), encoding="utf-8")
    del report[part]
    (quality_dir / "classifier_previous.json").write_text(json.dumps(report), encoding="utf-8")
    assert client.get("/demo/classifier").json()["previous"] is None
    (quality_dir / "classifier.json").write_text(json.dumps(report), encoding="utf-8")
    assert client.get("/demo/classifier").status_code == 503


def test_classifier_invalid_json_is_503(client, quality_dir):
    (quality_dir / "classifier.json").write_text("{nope", encoding="utf-8")
    response = client.get("/demo/classifier")
    assert response.status_code == 503
    assert "src.ml.training.train" not in response.json()["detail"]
