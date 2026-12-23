"""Drift and quality report over the anonymous interaction log of /chat (stage 4), logged in MLflow.

Usage:
  INTERACTION_LOG_PATH=artifacts/monitoring/interactions.jsonl uv run uvicorn api.main:app     # writes the log
  uv run python scripts/monitor_interactions.py --log artifacts/monitoring/interactions.jsonl  # this job

The oldest interactions (first 50% by default, --reference-fraction) are the reference and the newest the current
window; or pass --reference-log with an older file. Writes under artifacts/monitoring/ (not committed):
  interactions_report.html     Evidently data drift report (question shape, scores, latency, status, reason)
  interactions_summary.json    the numbers: drift per column, refusal/block/PII rates, latency and score percentiles
and logs a run in MLflow (experiment `interaction-monitoring`). The log has no question text (docs/observabilidade.md).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.monitoring.interactions import load_interactions, split_by_time  # noqa: E402
from src.monitoring.reports.interaction_report import InteractionSummary, run_interaction_report  # noqa: E402

DEFAULT_LOG = ROOT / "artifacts" / "monitoring" / "interactions.jsonl"
OUT_DIR = ROOT / "artifacts" / "monitoring"
MIN_ROWS = 20


def print_summary(summary: InteractionSummary) -> None:
    print(f"\n== {summary.title} (referência {summary.rows_reference} × atual {summary.rows_current} interações) ==")
    print(f"{'coluna':<20}{'teste':<28}{'score':>12}{'limiar':>9}  drift")
    for column in summary.columns:
        print(
            f"{column.column:<20}{column.method:<28}{column.score:>12.4g}{column.threshold:>9.3g}  "
            f"{'SIM' if column.drifted else 'não'}"
        )
    if summary.skipped_columns:
        print(f"Sem valores suficientes (mín. 5 por janela), não testadas: {', '.join(summary.skipped_columns)}")
    verdict = "DRIFT DO DATASET DETECTADO" if summary.dataset_drift else "sem drift do dataset"
    print(
        f"-> {summary.drifted_count} de {len(summary.columns)} colunas derivaram ({summary.drift_share:.0%}): "
        f"{', '.join(summary.drifted_columns) or 'nenhuma'}. {verdict}."
    )
    print("Qualidade (referência → atual):")
    for key in summary.quality_current:
        before, after = summary.quality_reference.get(key), summary.quality_current[key]
        print(f"  {key:<20}{before} → {after}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="JSONL das interações (janela atual)")
    parser.add_argument("--reference-log", type=Path, default=None, help="JSONL mais antigo, usado como referência")
    parser.add_argument(
        "--reference-fraction", type=float, default=0.5, help="parte mais antiga do --log (sem --reference-log)"
    )
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS, help="mínimo de interações em cada janela")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--no-mlflow", action="store_true", help="não registra no MLflow")
    args = parser.parse_args()

    if not args.log.exists():
        sys.exit(f"Log não encontrado: {args.log}. Suba a API com INTERACTION_LOG_PATH={args.log} e faça perguntas.")
    current_log = load_interactions(args.log)
    if args.reference_log:
        reference, current = load_interactions(args.reference_log).frame, current_log.frame
    else:
        reference, current = split_by_time(current_log.frame, args.reference_fraction)
    if len(reference) < args.min_rows or len(current) < args.min_rows:
        sys.exit(
            f"Poucas interações: referência {len(reference)}, atual {len(current)} (mínimo {args.min_rows} em cada). "
            "Acumule mais tráfego ou use --min-rows menor só para um teste."
        )
    if current_log.skipped_lines:
        print(f"Aviso: {current_log.skipped_lines} linha(s) inválida(s) ignorada(s).")

    html_path = args.out_dir / "interactions_report.html"
    summary = run_interaction_report(reference, current, "Interações do /chat", html_path)
    summary_path = args.out_dir / "interactions_summary.json"
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(summary)

    if not args.no_mlflow:
        from src.monitoring.reports.tracking import INTERACTION_EXPERIMENT, log_interaction_summary

        params = {"reference_fraction": args.reference_fraction if not args.reference_log else "reference-log"}
        run_id = log_interaction_summary("interactions", summary, params, [html_path, summary_path])
        print(f"\nMLflow: experimento `{INTERACTION_EXPERIMENT}`, execução {run_id[:8]}")
    print(f"\nRelatório: {html_path}")


if __name__ == "__main__":
    main()
