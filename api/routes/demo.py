"""Presentation page (/demo): the React build of frontend/ (Vite), served by the API, plus the drift reports.

The page calls /health, /triage and /chat from the browser (same origin), so it shows exactly what a client
gets. Build it with `cd frontend && npm ci && npm run build` (the Docker image does it). The Evidently reports are
static files produced by scripts/generate_drift_report.py and are served as they are.
"""

import json
import logging
import re
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr, ValidationError

from src.config import ROOT
from src.guardrails.pii import mask_pii

router = APIRouter(include_in_schema=False)
log = logging.getLogger(__name__)

DIST_DIR = ROOT / "frontend" / "dist"
EVIDENTLY_DIR = ROOT / "artifacts" / "evidently"
QUALITY_DIR = ROOT / "artifacts" / "quality"
QUALITY_MAX_BYTES = 2_000_000
REPORTS = {"degraded": "drift_report.html", "control": "drift_report_control.html"}
ASSET_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2"}
ASSET_NAME = re.compile(r"^[A-Za-z0-9_-]+\.(js|css|woff2)$")  # Vite's hashed file names; no separators, no dots before

# The page loads only its own files and calls only this API. Inline scripts and other origins are refused.
# Inline styles set from JavaScript (React and GSAP animations) go through the CSSOM, which CSP allows.
PAGE_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src data:; "
    "font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
PAGE_HEADERS = {
    "Content-Security-Policy": PAGE_CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# The Evidently reports are active HTML (inline React/Plotly). The sandbox gives them an opaque origin: their scripts
# run, but cannot read this API's cookies or storage, and cross-origin calls to /chat fail the CORS preflight.
REPORT_HEADERS = {
    "Content-Security-Policy": "sandbox allow-scripts allow-popups allow-downloads; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
QUALITY_NOT_GENERATED = "Relatório de qualidade não gerado: rode python -m src.rag.quality_report."
NOT_GENERATED = "Relatório de drift não gerado: rode scripts/generate_drift_report.py."
NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>Front não compilado</title>
<body style="font-family:system-ui;background:#05070d;color:#e6ebf5;padding:40px">
<h1>Front não compilado</h1><p>Rode <code>cd frontend &amp;&amp; npm ci &amp;&amp; npm run build</code> e recarregue.
A API continua em <a style="color:#38bdf8" href="/docs">/docs</a>.</p></body>"""


@router.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/demo")


@router.get("/demo")
@router.get("/demo/")
def demo_page():
    index = DIST_DIR / "index.html"
    if not index.is_file():
        return HTMLResponse(NOT_BUILT, status_code=503, headers={"Cache-Control": "no-store"})
    headers = {**PAGE_HEADERS, "Cache-Control": "no-cache"}
    return FileResponse(index, media_type="text/html; charset=utf-8", headers=headers)


@router.get("/demo/assets/{name}")
def demo_asset(name: str) -> FileResponse:
    # Only flat, hashed .js/.css/.woff2 names from the build folder: no path from the client reaches other files.
    path = DIST_DIR / "assets" / name
    if not ASSET_NAME.fullmatch(name) or not path.is_file():
        raise HTTPException(404)
    return FileResponse(
        path,
        media_type=ASSET_TYPES[path.suffix],
        headers={**PAGE_HEADERS, "Cache-Control": "public, max-age=31536000, immutable"},
    )


@router.get("/demo/drift/summary")
def drift_summary() -> dict:
    path = EVIDENTLY_DIR / "drift_summary.json"
    if not path.is_file():
        raise HTTPException(404, NOT_GENERATED)
    try:
        return _summary(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError) as error:  # malformed or from an older script version
        raise HTTPException(503, f"Resumo de drift inválido. {NOT_GENERATED}") from error


def _summary(summary: dict) -> dict:

    def part(name: str) -> dict:
        data = summary[name]
        return {
            "title": data["title"],
            "drifted_count": data["drifted_count"],
            "total_columns": len(data["columns"]),
            "dataset_drift": data["dataset_drift"],
            "reference_scores": data["reference_scores"],
            "current_scores": data["current_scores"],
            "columns": [
                {key: column[key] for key in ("column", "method", "score", "drifted")} for column in data["columns"]
            ],
        }

    return {
        "sample_size": summary["sample_size"],
        "degradations": summary["degradations"],
        "main": part("main"),
        "control": part("control"),
        "reports": {key: (EVIDENTLY_DIR / name).is_file() for key, name in REPORTS.items()},
    }


class _Kpi(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: StrictStr
    dataset: StrictStr
    label: StrictStr
    value: float
    n: StrictInt
    ci95: tuple[float, float] | None = None
    unit: StrictStr
    target: dict | None = None
    status: Literal["pass", "fail", "info"]


class _Input(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: StrictStr
    kind: StrictStr
    file: StrictStr
    sha256: StrictStr
    n: StrictInt


class _SweepRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    threshold: float
    false_refusal: float
    correct_refusal: float | None = None
    n_in_scope: StrictInt
    n_out_of_scope: StrictInt


class _Sweep(BaseModel):
    model_config = ConfigDict(extra="allow")
    dataset: StrictStr
    current: float
    rows: list[_SweepRow]


class _Failure(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: StrictStr
    dataset: StrictStr
    category: StrictStr
    question: StrictStr
    reason: StrictStr
    status: StrictStr
    expected_page: StrictInt | None = None
    detail: StrictStr


class _QualityReport(BaseModel):
    """What the Quality screen reads. Other sections of the file (datasets, followup, hard_cases...) pass through."""

    model_config = ConfigDict(extra="allow")
    schema_version: StrictStr
    is_sample: StrictBool = False
    generated_at: StrictStr
    inputs: list[_Input]
    kpis: list[_Kpi]
    threshold_sweep: _Sweep
    failures: list[_Failure]
    failure_reasons: list[StrictStr]


# Only these fields hold free text (a question typed by a person); hashes, ids and numbers must reach the screen intact.
FREE_TEXT_FIELDS = {"question", "detail", "label"}


def _scrub(value):
    """Free-text fields go out masked (e-mail, CPF, phone...), even if a report was written by hand."""
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    if isinstance(value, dict):
        return {
            key: mask_pii(item).text if key in FREE_TEXT_FIELDS and isinstance(item, str) else _scrub(item)
            for key, item in value.items()
        }
    return value


def _read_quality(name: str) -> dict | None:
    """The report if the file exists, is small, is JSON and has the whole schema the screen needs; else None."""
    # Fixed file names inside artifacts/quality: nothing from the client reaches the path.
    path = QUALITY_DIR / name
    if not path.is_file() or path.stat().st_size > QUALITY_MAX_BYTES:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        _QualityReport.model_validate(data)
    except (OSError, ValueError, ValidationError) as error:  # ValidationError is a ValueError; listed for clarity
        first = error.errors()[0] if isinstance(error, ValidationError) else None
        where = ".".join(str(part) for part in first["loc"]) if first else type(error).__name__
        log.warning("quality report %s ignored: invalid at %s", name, where)
        return None
    return data


QUALITY_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}


@router.get("/demo/quality")
def quality_report() -> JSONResponse:
    """Read-only: the last quality report (artifacts/quality/report.json) and, if present, the one before it
    (previous.json), for the delta. No model, no LLM and no file outside that folder is touched. A report that does
    not have the full schema is a 503; an invalid previous.json is only logged and left out."""
    if not (QUALITY_DIR / "report.json").is_file():
        raise HTTPException(404, QUALITY_NOT_GENERATED, headers=QUALITY_HEADERS)
    report = _read_quality("report.json")
    if report is None:
        message = "Relatório de qualidade inválido ou incompleto: gere de novo."
        raise HTTPException(503, message, headers=QUALITY_HEADERS)
    previous = _read_quality("previous.json")
    return JSONResponse({"report": _scrub(report), "previous": _scrub(previous)}, headers=QUALITY_HEADERS)


@router.get("/demo/drift/{report}")
def drift_report(report: str) -> FileResponse:
    name = REPORTS.get(report)
    if name is None or not (EVIDENTLY_DIR / name).is_file():
        raise HTTPException(404, "Relatório não encontrado.")
    return FileResponse(EVIDENTLY_DIR / name, media_type="text/html; charset=utf-8", headers=REPORT_HEADERS)


CLASSIFIER_NOT_GENERATED = "Relatório do classificador não gerado: rode python -m src.ml.training.train."


class _ClassifierRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: StrictStr
    f1_macro: float
    accuracy: float
    technical_accuracy: float


class _ClassifierClass(BaseModel):
    model_config = ConfigDict(extra="allow")
    label: StrictStr
    precision: float
    recall: float
    f1: float
    support: StrictInt


class _ClassifierTechnical(BaseModel):
    model_config = ConfigDict(extra="allow")
    accuracy: float
    f1_technical: float
    f1_non_technical: float
    confusion_matrix: list[list[StrictInt]]


class _ClassifierReport(BaseModel):
    """What the "Classificador" block reads. Other sections (calibration, routing, near_duplicates) pass through."""

    model_config = ConfigDict(extra="allow")
    schema_version: StrictStr
    generated_at: StrictStr
    champion: _ClassifierRow
    candidates: list[_ClassifierRow]
    per_class: list[_ClassifierClass]
    technical: _ClassifierTechnical


def _read_classifier(name: str) -> dict | None:
    """Same contract as _read_quality, for artifacts/quality/classifier.json and classifier_previous.json."""
    path = QUALITY_DIR / name
    if not path.is_file() or path.stat().st_size > QUALITY_MAX_BYTES:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        _ClassifierReport.model_validate(data)
    except (OSError, ValueError, ValidationError) as error:
        first = error.errors()[0] if isinstance(error, ValidationError) else None
        where = ".".join(str(part) for part in first["loc"]) if first else type(error).__name__
        log.warning("classifier report %s ignored: invalid at %s", name, where)
        return None
    return data


@router.get("/demo/classifier")
def classifier_report() -> JSONResponse:
    """Read-only: the last classifier report and, if present, the one before it. 404 when not generated, 503 when the
    file does not have the schema the screen needs. Metrics and queue names only: no ticket text."""
    if not (QUALITY_DIR / "classifier.json").is_file():
        raise HTTPException(404, CLASSIFIER_NOT_GENERATED, headers=QUALITY_HEADERS)
    report = _read_classifier("classifier.json")
    if report is None:
        raise HTTPException(
            503, "Relatório do classificador inválido ou incompleto: gere de novo.", headers=QUALITY_HEADERS
        )
    return JSONResponse(
        {"report": _scrub(report), "previous": _scrub(_read_classifier("classifier_previous.json"))},
        headers=QUALITY_HEADERS,
    )
