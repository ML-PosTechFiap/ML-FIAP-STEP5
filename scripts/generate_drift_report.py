"""Simulates data degradation and generates the Evidently drift reports (stage 3).

Usage: uv run python scripts/generate_drift_report.py [--seed 42] [--sample-size 750] [--no-mlflow]

Needs the downloaded data (scripts/download_data.py) and the trained model (python -m src.ml.training.train).
Writes under artifacts/evidently/:
  drift_report.html          degraded data × reference  → drift is flagged
  drift_report_control.html  untouched data × reference → no drift (proves the detector does not fire for nothing)
  drift_summary.json         the numbers of both reports and of each degradation applied alone
and logs both runs in MLflow (experiment `drift-monitoring`).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SEED  # noqa: E402
from src.monitoring.drift.experiment import DEFAULT_SAMPLE_SIZE, result_to_json, run_experiment  # noqa: E402
from src.monitoring.reports.evidently_report import DriftSummary  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "evidently"


def print_summary(summary: DriftSummary) -> None:
    print(f"\n== {summary.title} ({summary.rows_current} × {summary.rows_reference} linhas) ==")
    print(f"{'coluna':<20}{'teste':<28}{'score':>12}{'limiar':>9}  drift")
    for column in summary.columns:
        flag = "SIM" if column.drifted else "não"
        print(f"{column.column:<20}{column.method:<28}{column.score:>12.4g}{column.threshold:>9.3g}  {flag}")
    total = len(summary.columns)
    listed = ", ".join(summary.drifted_columns) or "nenhuma"
    verdict = "DRIFT DO DATASET DETECTADO" if summary.dataset_drift else "sem drift do dataset"
    print(f"-> {summary.drifted_count} de {total} colunas derivaram ({summary.drift_share:.0%}): {listed}. {verdict}.")
    if summary.reference_scores and summary.current_scores:
        ref, cur = summary.reference_scores, summary.current_scores
        print(
            f"   Classificação: acurácia {ref.accuracy:.3f} → {cur.accuracy:.3f}; "
            f"F1 macro {ref.f1_macro:.3f} → {cur.f1_macro:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--no-mlflow", action="store_true", help="não registra no MLflow")
    args = parser.parse_args()

    result = run_experiment(args.out_dir, seed=args.seed, sample_size=args.sample_size)
    summary_path = args.out_dir / "drift_summary.json"
    summary_path.write_text(result_to_json(result), encoding="utf-8")

    print_summary(result.main)
    print_summary(result.control)
    print("\n== Cada degradação sozinha ==")
    for name, summary in result.per_degradation.items():
        print(f"{name:<10} {summary.drifted_count} colunas: {', '.join(summary.drifted_columns) or 'nenhuma'}")

    if not args.no_mlflow:
        from src.monitoring.reports.tracking import EXPERIMENT, log_summary

        params = {"seed": result.seed, "sample_size": result.sample_size, **vars(result.config)}
        params.pop("applied", None)
        main_run = log_summary(
            "degraded",
            result.main,
            {**params, "degradations": ",".join(result.applied)},
            [args.out_dir / "drift_report.html", summary_path],
        )
        control_run = log_summary(
            "control", result.control, {**params, "degradations": "none"}, [args.out_dir / "drift_report_control.html"]
        )
        print(f"\nMLflow: experimento `{EXPERIMENT}`, execuções degraded={main_run[:8]} control={control_run[:8]}")
    print(f"\nRelatórios: {args.out_dir / 'drift_report.html'} e {args.out_dir / 'drift_report_control.html'}")


if __name__ == "__main__":
    main()
