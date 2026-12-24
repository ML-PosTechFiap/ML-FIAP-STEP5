import { Gauge, TriangleAlert } from "lucide-react";
import { Component, useEffect, useState, type ReactNode } from "react";

import { Badge, Card, Delta, SectionHeader } from "../components/ui";
import { api, errorMessage, type ClassifierReport, type ClassifierResponse, type ErrorBody } from "../lib/api";
import { dec, pct, signed } from "../lib/labels";
import { HonestEvaluation } from "./HonestEvaluation";

type Load =
  | { state: "loading" }
  | { state: "error"; message: string; missing: boolean }
  | { state: "ready"; data: ClassifierResponse };

const isReport = (value: unknown): value is ClassifierReport => {
  const report = value as ClassifierReport | undefined;
  return Boolean(report && report.champion && Array.isArray(report.per_class) && report.technical && Array.isArray(report.candidates));
};

function Metric({ label, value, change }: { label: string; value: number; change: number | null }) {
  return (
    <li className="rounded-xl border border-line bg-surface p-4 shadow-card">
      <div className="text-sm text-ink-2">{label}</div>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <span className="text-[28px] leading-9 font-semibold tracking-tight">{pct(value)}</span>
        {change !== null && (
          <Delta good={change >= 0}>
            <span className="sr-only">Variação contra o relatório anterior: </span>
            {signed(change * 100, 1)} p.p.
          </Delta>
        )}
      </div>
    </li>
  );
}

function Ready({ data }: { data: ClassifierResponse }) {
  const { report } = data;
  const previous = isReport(data.previous) ? data.previous : null;
  const champion = report.champion;
  const diff = (now: number, before: number | undefined) => (previous && before !== undefined ? now - before : null);
  const baseline = report.baseline;
  const technical = report.technical;
  const [[nonNon, nonTech], [techNon, techTech]] = technical.confusion_matrix;
  return (
    <div className="space-y-4">
      <p className="text-sm text-ink-2">
        Modelo em produção: <span className="font-mono">{champion.name}</span>
        {report.n_test ? ` · medido em ${report.n_test} chamados de teste` : ""} · gerado em{" "}
        <time dateTime={report.generated_at}>{new Date(report.generated_at).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" })}</time>
        {!previous && " · sem relatório anterior para comparar"}
      </p>
      <HonestEvaluation report={report} />
      <ul aria-label="Indicadores do classificador" className="grid gap-4 sm:grid-cols-3">
        <Metric label="F1 macro (10 filas)" value={champion.f1_macro} change={diff(champion.f1_macro, previous?.champion.f1_macro)} />
        <Metric label="Acerto técnico x não técnico" value={technical.accuracy} change={diff(technical.accuracy, previous?.technical.accuracy)} />
        <Metric label="Acerto exato da fila" value={champion.accuracy} change={diff(champion.accuracy, previous?.champion.accuracy)} />
      </ul>
      {baseline && (
        <p className="text-sm text-ink-2">
          Referência (<span className="font-mono">{baseline.name}</span>): F1 macro {pct(baseline.f1_macro)}, técnico x não técnico {pct(baseline.technical_accuracy)}.
          Ganho: {signed((champion.f1_macro - baseline.f1_macro) * 100, 1)} p.p. de F1 macro.
        </p>
      )}
      <Card className="p-5">
        <SectionHeader icon={Gauge} title="Por fila" />
        <div role="region" aria-label="Tabela de métricas por fila, role para os lados" tabIndex={0} className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          <table className="w-full min-w-[520px] text-left text-sm">
            <caption className="sr-only">Precisão, revocação e F1 de cada fila no conjunto de teste</caption>
            <thead>
              <tr className="border-b border-line text-xs text-ink-2">
                <th scope="col" className="pb-2 pr-3 font-medium">Fila</th>
                <th scope="col" className="pb-2 pr-3 text-right font-medium">Precisão</th>
                <th scope="col" className="pb-2 pr-3 text-right font-medium">Revocação</th>
                <th scope="col" className="pb-2 pr-3 text-right font-medium">F1</th>
                <th scope="col" className="pb-2 pr-3 text-right font-medium">F1 anterior</th>
                <th scope="col" className="pb-2 text-right font-medium">N</th>
              </tr>
            </thead>
            <tbody>
              {report.per_class.map((row) => {
                const before = previous?.per_class.find((item) => item.label === row.label)?.f1;
                return (
                  <tr key={row.label} className="border-b border-line last:border-0">
                    <th scope="row" className="py-2 pr-3 text-left font-medium">
                      {row.label} {row.technical && <Badge tone="info">técnica</Badge>}
                    </th>
                    <td className="py-2 pr-3 text-right">{pct(row.precision)}</td>
                    <td className="py-2 pr-3 text-right">{pct(row.recall)}</td>
                    <td className="py-2 pr-3 text-right">{pct(row.f1)}</td>
                    <td className="py-2 pr-3 text-right text-ink-2">{before === undefined ? "—" : pct(before)}</td>
                    <td className="py-2 text-right text-ink-2">{row.support}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
      <Card className="p-5">
        <SectionHeader icon={Gauge} title="Técnico x não técnico" />
        <p className="text-sm text-ink-2">
          F1 técnico {pct(technical.f1_technical)} · F1 não técnico {pct(technical.f1_non_technical)}. Dos {techNon + techTech} chamados técnicos, {techNon} foram
          previstos como não técnicos; dos {nonNon + nonTech} não técnicos, {nonTech} foram previstos como técnicos.
          {report.routing && ` Limiar da segunda fila no roteamento: ${dec(report.routing.top2_min_probability)}.`}
        </p>
      </Card>
      <Card className="p-5">
        <SectionHeader icon={Gauge} title="Modelos comparados" />
        <div role="region" aria-label="Tabela de modelos comparados, role para os lados" tabIndex={0} className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          <table className="w-full min-w-[520px] text-left text-sm">
            <caption className="sr-only">Modelos candidatos ordenados como foram treinados</caption>
            <thead>
              <tr className="border-b border-line text-xs text-ink-2">
                <th scope="col" className="pb-2 pr-3 font-medium">Modelo</th>
                <th scope="col" className="pb-2 pr-3 text-right font-medium">F1 macro</th>
                <th scope="col" className="pb-2 pr-3 text-right font-medium">Validação cruzada</th>
                <th scope="col" className="pb-2 text-right font-medium">Técnico x não</th>
              </tr>
            </thead>
            <tbody>
              {report.candidates.map((row) => (
                <tr key={row.name} className="border-b border-line last:border-0">
                  <th scope="row" className="py-2 pr-3 text-left font-mono font-normal">
                    {row.name} {row.name === champion.name && <Badge tone="ok">em produção</Badge>}
                  </th>
                  <td className="py-2 pr-3 text-right">{pct(row.f1_macro)}</td>
                  <td className="py-2 pr-3 text-right text-ink-2">
                    {row.cv_f1_macro_mean === undefined ? "—" : `${pct(row.cv_f1_macro_mean)} ± ${pct(row.cv_f1_macro_std ?? 0)}`}
                  </td>
                  <td className="py-2 text-right">{pct(row.technical_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <p role="alert" className="text-sm text-ink-2">
        Não foi possível mostrar o relatório do classificador: gere de novo com <code>python -m src.ml.training.train</code>.
      </p>
    );
  }
}

/** The "Classificador" block of the Quality screen: reads /demo/classifier, never the model. */
export function ClassifierBlock() {
  const [load, setLoad] = useState<Load>({ state: "loading" });

  useEffect(() => {
    let active = true;
    api
      .classifier()
      .then((result) => {
        if (!active) return;
        if (result.code === 200 && isReport((result.body as ClassifierResponse).report)) setLoad({ state: "ready", data: result.body as ClassifierResponse });
        else if (result.code === 200) setLoad({ state: "error", message: "Resposta sem os dados do classificador.", missing: false });
        else setLoad({ state: "error", message: errorMessage(result.body as ErrorBody), missing: result.code === 404 });
      })
      .catch(() => active && setLoad({ state: "error", message: "Não foi possível falar com a API.", missing: false }));
    return () => {
      active = false;
    };
  }, []);

  return (
    <section aria-labelledby="classifier-title" className="mt-10 space-y-4">
      <div>
        <h2 id="classifier-title" className="text-xl font-semibold tracking-tight">
          Classificador
        </h2>
        <p className="mt-1 text-sm text-ink-2">Qualidade da triagem de filas (10 filas) e da separação entre filas técnicas e não técnicas. Lido de um arquivo.</p>
      </div>
      {load.state === "loading" && <p role="status" className="text-sm text-ink-2">Carregando o relatório do classificador…</p>}
      {load.state === "error" && (
        <div role={load.missing ? "status" : "alert"} className="rounded-xl border border-line bg-surface p-5 shadow-card">
          <div className="flex items-center gap-2 font-medium">
            <TriangleAlert className="size-4 text-warn" aria-hidden />
            {load.missing ? "Ainda não há relatório do classificador" : "Não foi possível carregar o relatório do classificador"}
          </div>
          <p className="mt-1 text-sm text-ink-2">{load.message}</p>
        </div>
      )}
      {load.state === "ready" && (
        <Boundary>
          <Ready data={load.data} />
        </Boundary>
      )}
    </section>
  );
}
