"""Presentation page (/demo): a static front over the same API, plus the drift reports for the video.

The page calls /health, /triage and /chat from the browser (same origin), so it shows exactly what a client
gets. Everything the API returns is written with textContent, never as HTML. The Evidently reports are static
files produced by scripts/generate_drift_report.py and are served as they are.
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

from src.config import ROOT

router = APIRouter(include_in_schema=False)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static" / "demo"
EVIDENTLY_DIR = ROOT / "artifacts" / "evidently"
REPORTS = {"degraded": "drift_report.html", "control": "drift_report_control.html"}
ASSETS = {"app.css": "text/css; charset=utf-8", "app.js": "text/javascript; charset=utf-8"}

# The page loads only its own CSS/JS and calls only this API. Inline code and other origins are refused.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


@router.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/demo")


@router.get("/demo")
def demo_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8", headers=PAGE_HEADERS)


@router.get("/demo/assets/{name}")
def demo_asset(name: str) -> FileResponse:
    if name not in ASSETS:  # fixed list: no path from the client reaches the file system
        raise HTTPException(404)
    return FileResponse(STATIC_DIR / name, media_type=ASSETS[name], headers=PAGE_HEADERS)


@router.get("/demo/drift/summary")
def drift_summary() -> dict:
    path = EVIDENTLY_DIR / "drift_summary.json"
    if not path.is_file():
        raise HTTPException(404, "Relatório de drift não gerado: rode scripts/generate_drift_report.py.")
    summary = json.loads(path.read_text(encoding="utf-8"))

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


@router.get("/demo/drift/{report}")
def drift_report(report: str) -> FileResponse:
    name = REPORTS.get(report)
    if name is None or not (EVIDENTLY_DIR / name).is_file():
        raise HTTPException(404, "Relatório não encontrado.")
    # Evidently's HTML runs its own inline scripts, so the page CSP above does not apply here.
    return FileResponse(
        EVIDENTLY_DIR / name,
        media_type="text/html; charset=utf-8",
        headers={"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"},
    )
