"""Presentation page (/demo): the React build of frontend/ (Vite), served by the API, plus the drift reports.

The page calls /health, /triage and /chat from the browser (same origin), so it shows exactly what a client
gets. Build it with `cd frontend && npm ci && npm run build` (the Docker image does it). The Evidently reports are
static files produced by scripts/generate_drift_report.py and are served as they are.
"""

import json
import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from src.config import ROOT
from src.guardrails.pii import mask_pii

router = APIRouter(include_in_schema=False)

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


def _scrub(value):
    """Free text goes out masked (e-mail, CPF, phone...), even if a report was written by hand."""
    if isinstance(value, str):
        return mask_pii(value).text
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: _scrub(item) for key, item in value.items()}
    return value


def _read_quality(name: str) -> dict | None:
    # Fixed file names inside artifacts/quality: nothing from the client reaches the path.
    path = QUALITY_DIR / name
    if not path.is_file() or path.stat().st_size > QUALITY_MAX_BYTES:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = isinstance(data, dict) and isinstance(data.get("kpis"), list) and isinstance(data.get("failures"), list)
    return data if ok else None


@router.get("/demo/quality")
def quality_report() -> dict:
    """Read-only: the last quality report (artifacts/quality/report.json) and, if present, the one before it
    (previous.json), for the delta. No model, no LLM and no file outside that folder is touched."""
    if not (QUALITY_DIR / "report.json").is_file():
        raise HTTPException(404, QUALITY_NOT_GENERATED)
    report = _read_quality("report.json")
    if report is None:
        raise HTTPException(503, f"Relatório de qualidade inválido. {QUALITY_NOT_GENERATED}")
    return {"report": _scrub(report), "previous": _scrub(_read_quality("previous.json"))}


@router.get("/demo/drift/{report}")
def drift_report(report: str) -> FileResponse:
    name = REPORTS.get(report)
    if name is None or not (EVIDENTLY_DIR / name).is_file():
        raise HTTPException(404, "Relatório não encontrado.")
    return FileResponse(EVIDENTLY_DIR / name, media_type="text/html; charset=utf-8", headers=REPORT_HEADERS)
