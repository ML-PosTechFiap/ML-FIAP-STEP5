import { Activity, ArrowDownRight, ArrowUpRight, ExternalLink, FlaskConical, ShieldCheck, TriangleAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Card, CountUp, SectionTitle } from "../components/ui";
import { api, errorMessage, type DriftPart, type DriftSummary, type ErrorBody } from "../lib/api";
import { dec } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";

const DEGRADATION_LABEL: Record<string, string> = {
  surge: "Surto de uma categoria (Service Outages = 30%)",
  foreign: "15% dos tickets em alemão",
  truncate: "40% dos textos truncados",
  new_vocab: "25% citam um produto novo",
  noise: "35% com ruído (typos, caixa, lixo)",
};

const MAX_LOG = Math.log10(1 + 250);
// Drift strength on a log scale: -log10(p) squashed again, so p=0.05 and p=1e-224 both fit on one bar.
const strength = (p: number) => Math.min(1, Math.log10(1 + -Math.log10(Math.max(p, 1e-300))) / MAX_LOG);
const THRESHOLD = strength(0.05);

function PartCard({ part, alarm }: { part: DriftPart; alarm: boolean }) {
  const root = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      gsap.from(".col", { opacity: 0, x: -8, duration: d(0.4), stagger: d(0.05), ease: "power2.out", delay: d(0.2) });
      gsap.utils.toArray<HTMLElement>(".fill").forEach((fill) => {
        gsap.fromTo(fill, { scaleX: 0 }, { scaleX: Number(fill.dataset.value), duration: d(1), ease: "power3.out", delay: d(0.3) });
      });
    },
    { scope: root },
  );
  const accuracyDown = part.current_scores.accuracy < part.reference_scores.accuracy;
  return (
    <Card className={`p-5 ${alarm ? "ring-1 ring-bad/30" : "ring-1 ring-ok/25"}`}>
      <div ref={root}>
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className={`flex items-center gap-1.5 text-xs font-medium ${alarm ? "text-bad" : "text-ok"}`}>
              {alarm ? <TriangleAlert className="size-3.5" aria-hidden /> : <ShieldCheck className="size-3.5" aria-hidden />}
              {alarm ? "Drift detectado no dataset" : "Sem drift: nenhum alarme falso"}
            </div>
            <h3 className="mt-1 text-sm text-ink-300">{part.title}</h3>
          </div>
        </div>
        <div className="mt-4 flex items-end gap-6">
          <div>
            <div className={`text-5xl font-semibold tracking-tight ${alarm ? "text-bad" : "text-ok"}`}>
              <CountUp value={part.drifted_count} />
              <span className="text-2xl text-ink-400">/{part.total_columns}</span>
            </div>
            <div className="text-xs text-ink-400">colunas com drift</div>
          </div>
          <div className="pb-1 text-sm">
            <div className="text-xs text-ink-400">Acurácia do modelo</div>
            <div className="flex items-center gap-1.5 font-medium">
              {dec(part.reference_scores.accuracy, 3)}
              {accuracyDown ? <ArrowDownRight className="size-4 text-bad" aria-hidden /> : <ArrowUpRight className="size-4 text-ok" aria-hidden />}
              <span className={accuracyDown ? "text-bad" : "text-ok"}>{dec(part.current_scores.accuracy, 3)}</span>
            </div>
            <div className="text-xs text-ink-400">
              F1 macro {dec(part.reference_scores.f1_macro, 3)} → {dec(part.current_scores.f1_macro, 3)}
            </div>
          </div>
        </div>
        <div className="mt-5 space-y-2">
          {part.columns.map((column) => (
            <div key={column.column} className="col grid grid-cols-[128px_1fr_92px] items-center gap-3 text-xs">
              <span className="flex items-center gap-1.5 truncate font-mono text-ink-300">
                <span className={`size-1.5 shrink-0 rounded-full ${column.drifted ? "bg-bad shadow-[0_0_6px] shadow-bad" : "bg-ok"}`} />
                {column.column}
              </span>
              <div className="relative h-2 rounded-full bg-white/6">
                <div
                  className={`fill h-full origin-left rounded-full ${column.drifted ? "bg-gradient-to-r from-bad/60 to-bad" : "bg-gradient-to-r from-ok/50 to-ok"}`}
                  data-value={strength(column.score)}
                  style={{ transform: "scaleX(0)" }}
                />
                <span aria-hidden className="absolute -top-1 h-4 w-px bg-ink-100/60" style={{ left: `${THRESHOLD * 100}%` }} />
              </div>
              <span className="text-right font-mono whitespace-nowrap text-ink-400" title={column.method}>
                p={column.score.toExponential(1)}
              </span>
            </div>
          ))}
        </div>
        <p className="mt-3 text-[11px] text-ink-400">
          Barra: força do drift em escala log. A linha marca p = 0,05; à direita dela, a coluna deriva (K-S ou qui-quadrado).
        </p>
      </div>
    </Card>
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
    <div className="space-y-5">
      <Card className="p-5">
        <SectionTitle
          icon={<Activity className="size-4 text-brand-400" />}
          aside={
            summary && (
              <div className="flex flex-wrap gap-2">
                {summary.reports.degraded && <ReportLink href="/demo/drift/degraded">Relatório degradado</ReportLink>}
                {summary.reports.control && <ReportLink href="/demo/drift/control">Relatório de controle</ReportLink>}
              </div>
            )
          }
        >
          Observabilidade · data drift com Evidently AI
        </SectionTitle>
        <p className="mt-2 max-w-3xl text-sm text-ink-300">
          Para vigiar o modelo da triagem, o script <code className="font-mono text-ink-100">generate_drift_report.py</code> compara uma
          referência com uma amostra <b className="text-bad">degradada</b> de propósito e com um <b className="text-ok">controle</b> sem
          degradação{summary ? `, ${summary.sample_size} tickets cada` : ""}.
        </p>
        {summary && (
          <div className="mt-4 flex flex-wrap gap-2">
            {summary.degradations.map((name) => (
              <span key={name} className="inline-flex items-center gap-1.5 rounded-full bg-white/5 px-3 py-1 text-xs text-ink-300 ring-1 ring-white/10">
                <FlaskConical className="size-3 text-brand-400" aria-hidden />
                {DEGRADATION_LABEL[name] ?? name}
              </span>
            ))}
          </div>
        )}
      </Card>
      {error && <Card className="p-5 text-sm text-warn">{error}</Card>}
      {summary && (
        <div className="grid gap-5 lg:grid-cols-2">
          <PartCard part={summary.main} alarm={summary.main.dataset_drift} />
          <PartCard part={summary.control} alarm={summary.control.dataset_drift} />
        </div>
      )}
    </div>
  );
}

function ReportLink({ href, children }: { href: string; children: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="inline-flex items-center gap-1.5 rounded-xl bg-white/5 px-3 py-1.5 text-xs text-ink-100 ring-1 ring-white/10 transition hover:ring-brand-500/50"
    >
      {children}
      <ExternalLink className="size-3" aria-hidden />
    </a>
  );
}
