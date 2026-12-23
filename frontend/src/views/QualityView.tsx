import { ClipboardCheck, Hash, ListFilter, TriangleAlert } from "lucide-react";
import { Component, useEffect, useId, useState, type ReactNode } from "react";

import { Badge, Card, Delta, SectionHeader, PageHeader } from "../components/ui";
import { api, errorMessage, type ErrorBody, type QualityKpi, type QualityReport, type QualityResponse, type QualitySweepRow } from "../lib/api";
import { ClassifierBlock } from "./ClassifierBlock";
import { dec, pct, signed } from "../lib/labels";
import {
  CATEGORY_TEXT,
  DATASET_TEXT,
  REASON_TEXT,
  changedInputs,
  failureCategories,
  filterFailures,
  kpiDelta,
  shortHash,
} from "../lib/quality";

type Load = { state: "loading" } | { state: "error"; message: string; missing: boolean } | { state: "ready"; data: QualityResponse };

const dateText = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
};

const targetText = (kpi: QualityKpi) => (kpi.target ? `meta ${kpi.target.op} ${pct(kpi.target.value)}` : "sem meta");

function KpiCard({ kpi, previous }: { kpi: QualityKpi; previous: QualityReport | null }) {
  const delta = kpiDelta(kpi, previous);
  const tone = kpi.status === "pass" ? "ok" : kpi.status === "fail" ? "bad" : "info";
  const statusText = { pass: "Na meta", fail: "Fora da meta", info: "Informativo" }[kpi.status];
  return (
    <li className="rounded-xl border border-line bg-surface p-4 shadow-card">
      <div className="flex items-start justify-between gap-2">
        <div className="text-sm text-ink-2">{kpi.label}</div>
        <span className="shrink-0 whitespace-nowrap">
          <Badge tone={tone}>{statusText}</Badge>
        </span>
      </div>
      <div className="mt-1 text-xs text-ink-3">{DATASET_TEXT[kpi.dataset] ?? kpi.dataset}</div>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <span className="text-[28px] leading-9 font-semibold tracking-tight">{pct(kpi.value)}</span>
        {delta && (
          <Delta good={delta.good}>
            <span className="sr-only">Variação contra o relatório anterior: </span>
            {signed(delta.change * 100, 1)} p.p.
          </Delta>
        )}
      </div>
      <div className="mt-1 text-xs text-ink-2">
        N = {kpi.n}
        {kpi.ci95 && ` · IC95 ${pct(kpi.ci95[0])} a ${pct(kpi.ci95[1])}`}
        {` · ${targetText(kpi)}`}
      </div>
    </li>
  );
}

const W = 560;
const H = 220;
const PAD = { left: 44, right: 16, top: 12, bottom: 32 };

function SweepChart({ rows, current, dataset }: { rows: QualitySweepRow[]; current: number; dataset: string }) {
  const plot = useId();
  if (rows.length < 2) return <p className="text-sm text-ink-2">Sem varredura de limiar neste relatório.</p>;
  const lo = rows[0].threshold;
  const hi = rows[rows.length - 1].threshold;
  const x = (t: number) => PAD.left + ((t - lo) / (hi - lo)) * (W - PAD.left - PAD.right);
  const y = (v: number) => PAD.top + (1 - v) * (H - PAD.top - PAD.bottom);
  const line = (pick: (row: QualitySweepRow) => number | null) =>
    rows
      .filter((row) => pick(row) !== null)
      .map((row, index) => `${index ? "L" : "M"}${x(row.threshold).toFixed(1)},${y(pick(row) as number).toFixed(1)}`)
      .join(" ");
  const summary = `Recusas por limiar de relevância, ${DATASET_TEXT[dataset] ?? dataset}. Limiar atual ${dec(current)}. Falsas recusas e recusas corretas na tabela abaixo.`;
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={plot} className="h-auto w-full">
        <title id={plot}>{summary}</title>
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
          <g key={tick}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y(tick)} y2={y(tick)} className="stroke-line" />
            <text x={PAD.left - 6} y={y(tick) + 4} textAnchor="end" className="fill-ink-3 text-[11px]">
              {Math.round(tick * 100)}%
            </text>
          </g>
        ))}
        {rows.map((row) => (
          <text key={row.threshold} x={x(row.threshold)} y={H - 10} textAnchor="middle" className="fill-ink-3 text-[11px]">
            {dec(row.threshold)}
          </text>
        ))}
        <line x1={x(current)} x2={x(current)} y1={PAD.top} y2={H - PAD.bottom} strokeDasharray="4 3" className="stroke-ink-2" />
        <text x={x(current) + 4} y={PAD.top + 10} className="fill-ink-2 text-[11px]">
          atual {dec(current)}
        </text>
        <path d={line((row) => row.correct_refusal)} fill="none" strokeWidth={2.5} className="stroke-ok" />
        <path d={line((row) => row.false_refusal)} fill="none" strokeWidth={2.5} strokeDasharray="6 3" className="stroke-bad" />
        {rows.map((row) => (
          <g key={row.threshold}>
            <circle cx={x(row.threshold)} cy={y(row.false_refusal)} r={3} className="fill-bad" />
            {row.correct_refusal !== null && <circle cx={x(row.threshold)} cy={y(row.correct_refusal)} r={3} className="fill-ok" />}
          </g>
        ))}
      </svg>
      <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-2">
        <li className="flex items-center gap-2">
          <span aria-hidden className="h-0.5 w-6 bg-ok" /> Recusa correta (fora do escopo)
        </li>
        <li className="flex items-center gap-2">
          <span aria-hidden className="h-0 w-6 border-t-2 border-dashed border-bad" /> Falsa recusa (dentro do escopo)
        </li>
      </ul>
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer rounded-md text-ink-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          Ver os números do gráfico
        </summary>
        <table className="mt-2 w-full text-xs">
          <caption className="sr-only">Falsa recusa e recusa correta por limiar</caption>
          <thead>
            <tr className="border-b border-line text-left text-ink-2">
              <th scope="col" className="pb-1 font-medium">Limiar</th>
              <th scope="col" className="pb-1 text-right font-medium">Falsa recusa</th>
              <th scope="col" className="pb-1 text-right font-medium">Recusa correta</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.threshold} className="border-b border-line last:border-0">
                <th scope="row" className="py-1 text-left font-mono font-normal">{dec(row.threshold)}</th>
                <td className="py-1 text-right">{pct(row.false_refusal)} <span className="text-ink-3">(N={row.n_in_scope})</span></td>
                <td className="py-1 text-right">{pct(row.correct_refusal)} <span className="text-ink-3">(N={row.n_out_of_scope})</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

const PAGE_SIZE = 25;

function Failures({ report }: { report: QualityReport }) {
  const [category, setCategory] = useState<string | null>(null);
  const [limit, setLimit] = useState(PAGE_SIZE);
  const categories = failureCategories(report.failures);
  const filtered = filterFailures(report.failures, category);
  const shown = filtered.slice(0, limit);
  const pick = (next: string | null) => {
    setCategory(next);
    setLimit(PAGE_SIZE);
  };
  const chip = (active: boolean) =>
    `rounded-full border px-3 py-1 text-xs font-medium transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
      active ? "border-accent bg-accent text-on-accent" : "border-line bg-surface text-ink-2 hover:bg-canvas"
    }`;
  return (
    <Card className="p-5">
      <SectionHeader icon={ListFilter} title="Falhas" action={<span className="text-sm text-ink-2" aria-live="polite">{filtered.length} de {report.failures.length}</span>} />
      {report.failures.length === 0 ? (
        <p className="text-sm text-ink-2">Nenhuma falha neste relatório.</p>
      ) : (
        <>
          <div role="group" aria-label="Filtrar por categoria" className="mb-4 flex flex-wrap gap-2">
            <button type="button" aria-pressed={category === null} onClick={() => pick(null)} className={chip(category === null)}>
              Todas ({report.failures.length})
            </button>
            {categories.map((item) => (
              <button key={item.category} type="button" aria-pressed={category === item.category} onClick={() => pick(item.category)} className={chip(category === item.category)}>
                {CATEGORY_TEXT[item.category] ?? item.category} ({item.count})
              </button>
            ))}
          </div>
          <div role="region" aria-label="Tabela de perguntas que falharam, role para os lados" tabIndex={0} className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
            <table className="w-full min-w-[640px] text-left text-sm">
              <caption className="sr-only">Perguntas que falharam{category ? `, categoria ${CATEGORY_TEXT[category] ?? category}` : ""}</caption>
              <thead>
                <tr className="border-b border-line text-xs text-ink-2">
                  <th scope="col" className="pb-2 pr-3 font-medium">Pergunta</th>
                  <th scope="col" className="pb-2 pr-3 font-medium">Categoria</th>
                  <th scope="col" className="pb-2 pr-3 font-medium">Motivo</th>
                  <th scope="col" className="pb-2 pr-3 font-medium">Página</th>
                  <th scope="col" className="pb-2 font-medium">Detalhe</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((failure) => (
                  <tr key={failure.id} className="border-b border-line align-top last:border-0">
                    <td className="py-2 pr-3">
                      {failure.question}
                      <div className="font-mono text-xs text-ink-3">{failure.id}</div>
                    </td>
                    <td className="py-2 pr-3 whitespace-nowrap">{CATEGORY_TEXT[failure.category] ?? failure.category}</td>
                    <td className="py-2 pr-3">{REASON_TEXT[failure.reason] ?? failure.reason}</td>
                    <td className="py-2 pr-3">{failure.expected_page ?? "—"}</td>
                    <td className="py-2 text-xs text-ink-2">{failure.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {filtered.length > shown.length && (
            <div className="mt-3 flex items-center gap-3 text-sm text-ink-2">
              <span>Mostrando {shown.length} de {filtered.length}</span>
              <button type="button" onClick={() => setLimit((value) => value + PAGE_SIZE)} className={chip(false)}>
                Mostrar mais {Math.min(PAGE_SIZE, filtered.length - shown.length)}
              </button>
            </div>
          )}
        </>
      )}
    </Card>
  );
}

function Inputs({ report, previous, changed }: { report: QualityReport; previous: QualityReport | null; changed: string[] }) {
  return (
    <Card className="p-5">
      <SectionHeader icon={Hash} title="Entradas e hash" />
      <p className="mb-3 text-sm text-ink-2">
        Gerado em <time dateTime={report.generated_at}>{dateText(report.generated_at)}</time>
        {previous && <> · anterior em <time dateTime={previous.generated_at}>{dateText(previous.generated_at)}</time></>}
      </p>
      <div role="region" aria-label="Tabela de entradas e hashes, role para os lados" tabIndex={0} className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
        <table className="w-full min-w-[480px] text-left text-sm">
          <caption className="sr-only">Arquivos de entrada do relatório e seus hashes SHA-256</caption>
          <thead>
            <tr className="border-b border-line text-xs text-ink-2">
              <th scope="col" className="pb-2 pr-3 font-medium">Conjunto</th>
              <th scope="col" className="pb-2 pr-3 font-medium">N</th>
              <th scope="col" className="pb-2 font-medium">SHA-256</th>
            </tr>
          </thead>
          <tbody>
            {report.inputs.map((input) => (
              <tr key={input.name} className="border-b border-line last:border-0">
                <th scope="row" className="py-2 pr-3 font-medium">{input.name}</th>
                {input.skipped ? (
                  <td colSpan={2} className="py-2 text-ink-2">ignorado</td>
                ) : (
                  <>
                    <td className="py-2 pr-3">{input.n}</td>
                    <td className="py-2 font-mono text-xs" title={input.sha256}>
                      {shortHash(input.sha256)}
                      {changed.includes(input.name) && <span className="ml-2"><Badge tone="warn">mudou</Badge></span>}
                    </td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export function QualityView() {
  const [load, setLoad] = useState<Load>({ state: "loading" });

  useEffect(() => {
    let active = true;
    api
      .quality()
      .then((result) => {
        if (!active) return;
        if (result.code === 200) setLoad({ state: "ready", data: result.body as QualityResponse });
        else setLoad({ state: "error", message: errorMessage(result.body as ErrorBody), missing: result.code === 404 });
      })
      .catch(() => active && setLoad({ state: "error", message: "Não foi possível falar com a API.", missing: false }));
    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <PageHeader
        title="Qualidade"
        description="Resultado do relatório offline de qualidade do RAG: acerto, recusas, limiar de relevância e as perguntas que falharam. Lido de um arquivo, sem chamar o LLM."
      />
      {load.state === "loading" && (
        <p role="status" className="flex items-center gap-2 text-sm text-ink-2">
          <ClipboardCheck className="size-4 animate-pulse" aria-hidden /> Carregando o relatório de qualidade…
        </p>
      )}
      {load.state === "error" && (
        <div role={load.missing ? "status" : "alert"} className="rounded-xl border border-line bg-surface p-5 shadow-card">
          <div className="flex items-center gap-2 font-medium">
            <TriangleAlert className="size-4 text-warn" aria-hidden />
            {load.missing ? "Ainda não há relatório" : "Não foi possível carregar o relatório"}
          </div>
          <p className="mt-1 text-sm text-ink-2">{load.message}</p>
        </div>
      )}
      {load.state === "ready" && (
        <Boundary>
          <Ready data={load.data} />
        </Boundary>
      )}
      <ClassifierBlock />
    </>
  );
}

/** Missing optional sections never blank the screen: empty lists stand in for them. */
function withDefaults(report: QualityReport): QualityReport {
  return {
    ...report,
    inputs: report.inputs ?? [],
    kpis: report.kpis ?? [],
    failures: report.failures ?? [],
    failure_reasons: report.failure_reasons ?? [],
    threshold_sweep: {
      dataset: report.threshold_sweep?.dataset ?? "",
      current: report.threshold_sweep?.current ?? 0,
      rows: report.threshold_sweep?.rows ?? [],
    },
  };
}

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="rounded-xl border border-line bg-surface p-5 shadow-card">
        <div className="flex items-center gap-2 font-medium">
          <TriangleAlert className="size-4 text-warn" aria-hidden /> Não foi possível mostrar este relatório
        </div>
        <p className="mt-1 text-sm text-ink-2">O arquivo tem um formato que a tela não entende. Gere o relatório de novo.</p>
      </div>
    );
  }
}

function Ready({ data }: { data: QualityResponse }) {
  const report = withDefaults(data.report);
  const previous = data.previous ? withDefaults(data.previous) : null;
  const changed = changedInputs(report, previous);
  return (
    <div className="space-y-6">
      {report.is_sample && (
        <div role="note" className="flex items-start gap-2 rounded-xl border border-warn/30 bg-warn-soft p-3 text-sm text-warn">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          <span>Relatório de exemplo: os números são ilustrativos, não uma medição real.</span>
        </div>
      )}
      {changed.length > 0 && (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-warn/30 bg-warn-soft p-3 text-sm text-warn">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          <span>
            O hash de {changed.join(", ")} mudou desde o relatório anterior: as perguntas não são as mesmas, então a variação pode não ser comparável.
          </span>
        </div>
      )}
      {!previous && <p className="text-sm text-ink-2">Sem relatório anterior: as variações aparecem quando houver um segundo relatório.</p>}
      <ul aria-label="Indicadores" className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {report.kpis.map((kpi) => (
          <KpiCard key={`${kpi.dataset}:${kpi.id}`} kpi={kpi} previous={previous} />
        ))}
      </ul>
      <Card className="p-5">
        <SectionHeader icon={ClipboardCheck} title="Limiar de relevância" />
        <SweepChart rows={report.threshold_sweep.rows} current={report.threshold_sweep.current} dataset={report.threshold_sweep.dataset} />
      </Card>
      <Failures report={report} />
      <Inputs report={report} previous={previous} changed={changed} />
    </div>
  );
}
