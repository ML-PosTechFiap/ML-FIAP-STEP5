import { ChartNoAxesColumn, ExternalLink, FileText, Gauge, Target, TriangleAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Badge, Card, Delta, KpiCard, Label, PageHeader, SectionHeader } from "../components/ui";
import { api, errorMessage, type DriftPart, type DriftSummary, type ErrorBody } from "../lib/api";
import { dec } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";

const DEGRADATION_LABEL: Record<string, string> = {
  surge: "Surto de uma categoria (Service Outages = 30%)",
  foreign: "15% dos tickets em alemão",
  truncate: "40% dos textos truncados",
  new_vocab: "25% citam um produto novo",
  noise: "35% com ruído (erros de digitação, caixa, lixo)",
};

// Variation helpers: neutral at 0 (rounded to 3 digits), explicit "+" on gains.
const trend = (change: number) => (Math.abs(change) < 0.0005 ? null : change > 0);
const signed = (change: number) => (change > 0.0005 ? "+" : "") + dec(change, 3);

const MAX_LOG = Math.log10(1 + 250);
// Drift strength on a log scale, so p=0.05 and p=1e-224 both fit on one bar.
const strength = (p: number) => Math.min(1, Math.log10(1 + -Math.log10(Math.max(p, 1e-300))) / MAX_LOG);
const THRESHOLD = strength(0.05);

function PartCard({ part }: { part: DriftPart }) {
  const root = useRef<HTMLDivElement>(null);
  const alarm = part.dataset_drift;
  useGSAP(
    () => {
      gsap.utils.toArray<HTMLElement>(".fill").forEach((fill) => {
        gsap.fromTo(fill, { scaleX: 0 }, { scaleX: Number(fill.dataset.value), duration: d(0.7), ease: "power2.out" });
      });
    },
    { scope: root },
  );
  return (
    <Card className="p-5">
      <div ref={root}>
        <SectionHeader icon={ChartNoAxesColumn} title={part.title} action={<Badge tone={alarm ? "bad" : "ok"}>{alarm ? "Drift detectado" : "Sem drift"}</Badge>} />
        <div className="mt-4 flex flex-wrap items-end gap-x-10 gap-y-3">
          <div>
            <div className="text-3xl font-semibold tracking-tight">
              {part.drifted_count} <span className="text-lg font-normal text-ink-3">de {part.total_columns}</span>
            </div>
            <div className="text-xs text-ink-3">colunas com drift</div>
          </div>
          <div className="text-sm">
            <div className="text-xs text-ink-3">Acurácia do modelo</div>
            <div className="font-medium">
              {dec(part.reference_scores.accuracy, 3)} →{" "}
              <span className={part.current_scores.accuracy < part.reference_scores.accuracy ? "text-bad" : "text-ok"}>
                {dec(part.current_scores.accuracy, 3)}
              </span>
            </div>
          </div>
          <div className="text-sm">
            <div className="text-xs text-ink-3">F1 macro</div>
            <div className="font-medium">
              {dec(part.reference_scores.f1_macro, 3)} → {dec(part.current_scores.f1_macro, 3)}
            </div>
          </div>
        </div>
        <table className="mt-5 w-full text-xs">
          <thead>
            <tr className="border-b border-line text-left text-ink-3">
              <th className="pb-2 font-medium">Coluna</th>
              <th className="pb-2 font-medium">Força do drift</th>
              <th className="pb-2 text-right font-medium">p-valor</th>
            </tr>
          </thead>
          <tbody>
            {part.columns.map((column) => (
              <tr key={column.column} className="border-b border-line last:border-0">
                <td className="py-2 pr-3 font-mono text-xs text-ink-2">{column.column}</td>
                <td className="w-1/2 py-2 pr-3">
                  <div className="relative h-1.5 rounded-full bg-line">
                    <div
                      className={`fill h-full origin-left rounded-full ${column.drifted ? "bg-bad" : "bg-ok"}`}
                      data-value={strength(column.score)}
                      style={{ transform: `scaleX(${strength(column.score)})` }}
                    />
                    <span aria-hidden className="absolute -top-1 h-3.5 w-px bg-ink-3" style={{ left: `${THRESHOLD * 100}%` }} />
                  </div>
                </td>
                <td className="py-2 text-right font-mono whitespace-nowrap text-ink-3" title={column.method}>
                  {column.score.toExponential(1)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs text-ink-3">Escala logarítmica. O traço marca p = 0,05: à direita dele, a coluna deriva (K-S ou qui-quadrado).</p>
      </div>
    </Card>
  );
}

function ReportLink({ href, children }: { href: string; children: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink shadow-card transition hover:bg-canvas"
    >
      <FileText className="size-4 text-accent" aria-hidden />
      {children}
      <ExternalLink className="size-3.5 text-ink-3" aria-hidden />
    </a>
  );
}

export function DriftView() {
  const [summary, setSummary] = useState<DriftSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .drift()
      .then((result) => {
        if (result.code === 200) setSummary(result.body as DriftSummary);
        else setError(errorMessage(result.body as ErrorBody));
      })
      .catch(() => setError("Não foi possível falar com a API."));
  }, []);

  return (
    <>
      <PageHeader
        title="Observabilidade"
        description={
          <>
            Para vigiar o modelo da triagem, o script <code className="font-mono text-sm">generate_drift_report.py</code> compara uma
            referência com uma amostra degradada de propósito e com um controle sem degradação
            {summary ? `, ${summary.sample_size} tickets cada` : ""}. Os relatórios são gerados com o Evidently AI.
          </>
        }
        aside={
          summary && (
            <div className="flex flex-wrap gap-2">
              {summary.reports.degraded && <ReportLink href="/demo/drift/degraded">Relatório degradado</ReportLink>}
              {summary.reports.control && <ReportLink href="/demo/drift/control">Relatório de controle</ReportLink>}
            </div>
          )
        }
      />
      {error && <Card className="p-5 text-sm text-warn">{error}</Card>}
      {summary && (
        <>
          <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              icon={TriangleAlert}
              tone={summary.main.dataset_drift ? "bad" : "ok"}
              label="Colunas com drift (degradado)"
              value={summary.main.drifted_count}
              unit={`de ${summary.main.total_columns}`}
            />
            <KpiCard
              icon={Gauge}
              tone={summary.control.dataset_drift ? "bad" : "ok"}
              label="Colunas com drift (controle)"
              value={summary.control.drifted_count}
              unit={`de ${summary.control.total_columns}`}
            />
            <KpiCard
              icon={Target}
              tone="info"
              label="Acurácia no degradado"
              value={dec(summary.main.current_scores.accuracy, 3)}
              delta={
                <Delta good={trend(summary.main.current_scores.accuracy - summary.main.reference_scores.accuracy)}>
                  {signed(summary.main.current_scores.accuracy - summary.main.reference_scores.accuracy)}
                </Delta>
              }
            />
            <KpiCard
              icon={ChartNoAxesColumn}
              tone="accent"
              label="F1 macro no degradado"
              value={dec(summary.main.current_scores.f1_macro, 3)}
              delta={
                <Delta good={trend(summary.main.current_scores.f1_macro - summary.main.reference_scores.f1_macro)}>
                  {signed(summary.main.current_scores.f1_macro - summary.main.reference_scores.f1_macro)}
                </Delta>
              }
            />
          </div>
          <Card className="mb-6 p-5">
            <Label>Degradações simuladas na amostra corrente</Label>
            <ul className="mt-2 grid gap-x-8 gap-y-1 text-sm text-ink-2 sm:grid-cols-2">
              {summary.degradations.map((name) => (
                <li key={name} className="flex gap-2">
                  <span className="mt-2 size-1 shrink-0 rounded-full bg-ink-3" />
                  {DEGRADATION_LABEL[name] ?? name}
                </li>
              ))}
            </ul>
          </Card>
          <div className="grid gap-6 lg:grid-cols-2">
            <PartCard part={summary.main} />
            <PartCard part={summary.control} />
          </div>
        </>
      )}
    </>
  );
}
