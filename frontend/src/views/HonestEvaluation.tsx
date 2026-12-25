import { ShieldCheck } from "lucide-react";

import { Badge, Card, SectionHeader } from "../components/ui";
import type { ClassifierReport, EvaluationPart, Interval } from "../lib/api";
import { dec, pct } from "../lib/labels";

const intervalLabel = (part: EvaluationPart) => (part.unit === "group" ? "IC95% por grupo" : part.unit === "row" ? "IC95% por chamado" : "IC95%");
const interval = (part: EvaluationPart) => `${pct(part.f1_macro.value)} (${intervalLabel(part)} ${pct(part.f1_macro.low)} a ${pct(part.f1_macro.high)})`;
const hasGroups = (part: EvaluationPart) => part.unit === "group" && isNumber(part.n_groups);
const count = (part: EvaluationPart) => (hasGroups(part) ? `${part.n} (${part.n_groups} grupos)` : String(part.n));

const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const isIncoherentInterval = (value: Interval) => value.low > value.value || value.value > value.high;
const isInterval = (value: unknown): value is Interval => {
  const item = value as Interval | null | undefined;
  return !!item && isNumber(item.value) && isNumber(item.low) && isNumber(item.high);
};
const isPart = (value: unknown): value is EvaluationPart => {
  const item = value as EvaluationPart | null | undefined;
  return !!item && isNumber(item.n) && isInterval(item.f1_macro);
};
/** A report written by hand or cut short must not crash the screen: every number we read is checked first. */
function isReadable(report: ClassifierReport): boolean {
  const evaluation = report?.champion?.evaluation;
  if (!evaluation) return true;
  const { old_split, leak_free, hard_subset, external } = evaluation;
  return isPart(old_split) && isPart(leak_free) && isPart(hard_subset) && !!external && (external.available === false || isPart(external));
}

type Row = { key: string; letter?: string; title: string; hint: string; part: EvaluationPart | null; valid?: boolean };

/** Rows of the table: everything comes from `champion.evaluation` of the generated report, nothing is typed here. */
function rows(report: ClassifierReport): Row[] | null {
  const evaluation = report.champion.evaluation;
  if (!evaluation) return null;
  const { old_split, leak_free, hard_subset, external } = evaluation;
  return [
    { key: "old_split", letter: "a", title: "Split antigo", hint: "sorteio simples: tickets quase repetidos caem nos dois lados", part: old_split },
    { key: "leak_free", letter: "b", title: "Split sem vazamento", hint: "grupos de tickets parecidos ficam todos do mesmo lado", part: leak_free, valid: true },
    { key: "hard_subset", letter: "c", title: "Subconjunto difícil", hint: "só tickets sem parecido próximo no treino", part: hard_subset },
    {
      key: "external",
      title: "Conjunto externo",
      hint: external.available ? "tickets escritos fora do dataset de treino" : "conjunto externo não encontrado ao gerar o relatório",
      part: external.available ? external : null,
    },
  ];
}

/** "Avaliação honesta" of the Quality screen: F1 macro with 95% intervals of the current champion, read from the report. */
export function HonestEvaluation({ report }: { report: ClassifierReport }) {
  if (!isReadable(report)) {
    return (
      <section aria-labelledby="honest-title" className="space-y-4">
        <Card className="p-5">
          <SectionHeader icon={ShieldCheck} title="Avaliação honesta" />
          <h3 id="honest-title" className="sr-only">
            Avaliação honesta do classificador
          </h3>
          <div role="alert" className="text-sm text-ink-2">
            <p className="font-medium text-ink">Não foi possível ler a avaliação deste relatório.</p>
            <p className="mt-1">Os números estão incompletos ou fora do formato esperado. Gere o relatório de novo com <code>python -m src.ml.training.train</code>.</p>
          </div>
        </Card>
      </section>
    );
  }
  const table = rows(report);
  const champion = report.champion;
  const leakFree = champion.evaluation?.leak_free;
  const oldValue = (report.old_split_champion ?? champion).evaluation?.old_split.f1_macro.value;
  const hasIncoherent = table?.some((row) => row.part && isIncoherentInterval(row.part.f1_macro)) ?? false;
  return (
    <section aria-labelledby="honest-title" className="space-y-4">
      <Card className="p-5">
        <SectionHeader icon={ShieldCheck} title="Avaliação honesta" />
        <h3 id="honest-title" className="sr-only">
          Avaliação honesta do classificador
        </h3>
        {!table || !leakFree ? (
          <div role="status" className="text-sm text-ink-2">
            <p className="font-medium text-ink">Este relatório não traz a avaliação sem vazamento.</p>
            <p className="mt-1">Gere de novo com <code>python -m src.ml.training.train</code> para ver o F1 macro com intervalo de confiança.</p>
          </div>
        ) : (
          <>
            <div className="rounded-xl border border-line bg-surface p-4" data-testid="valid-number">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone="ok">Número válido</Badge>
                <span className="text-sm text-ink-2">F1 macro no split sem vazamento (b)</span>
              </div>
              <div className="mt-2 text-[28px] leading-9 font-semibold tracking-tight">{pct(leakFree.f1_macro.value)}</div>
              <p className="text-sm text-ink-2">{intervalLabel(leakFree)} {pct(leakFree.f1_macro.low)} a {pct(leakFree.f1_macro.high)}, em {leakFree.n} chamados{hasGroups(leakFree) ? ` de ${leakFree.n_groups} grupos` : ""}.</p>
              {oldValue !== undefined && (
                <p className="mt-2 text-sm">
                  O {dec(oldValue, 3)} antigo vinha de tickets quase repetidos: o mesmo texto aparecia no treino e no teste, então o modelo só reconhecia o que já tinha visto.
                </p>
              )}
            </div>
            <p className="mt-3 text-sm text-ink-2">
              Modelo em produção: <span className="font-mono">{champion.name}</span>
              {report.champion_changed && report.old_split_champion && (
                <>
                  {" "}(no split antigo o escolhido era <span className="font-mono">{report.old_split_champion.name}</span>)
                </>
              )}
              .
            </p>
            {hasIncoherent && (
              <div role="alert" className="mt-3 rounded-lg border border-warn/40 bg-warn-soft p-3 text-sm text-ink">
                <span className="font-medium text-warn">Intervalo de confiança incoerente:</span> pelo menos uma avaliação tem limite inferior maior que o valor ou valor maior que o limite superior.
              </div>
            )}
            <div role="region" aria-label="F1 macro por tipo de avaliação, role para os lados" tabIndex={0} className="mt-3 overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
              <table className="w-full min-w-[560px] text-left text-sm">
                <caption className="sr-only">F1 macro com intervalo de confiança de 95% do modelo em produção, por tipo de avaliação</caption>
                <thead>
                  <tr className="border-b border-line text-xs text-ink-2">
                    <th scope="col" className="pb-2 pr-3 font-medium">Avaliação</th>
                    <th scope="col" className="pb-2 pr-3 text-right font-medium">F1 macro</th>
                    <th scope="col" className="pb-2 text-right font-medium">Chamados</th>
                  </tr>
                </thead>
                <tbody>
                  {table.map((row) => (
                    <tr key={row.key} className="border-b border-line last:border-0">
                      <th scope="row" className="py-2 pr-3 text-left font-medium">
                        {row.letter ? `(${row.letter}) ` : ""}{row.title} {row.valid && <Badge tone="ok">válido</Badge>}
                        <span className="block text-xs font-normal text-ink-2">{row.hint}</span>
                      </th>
                      <td className="py-2 pr-3 text-right">
                        {row.part ? (
                          <>
                            {interval(row.part)}
                            {isIncoherentInterval(row.part.f1_macro) && (
                              <span className="ml-2 inline-block">
                                <Badge tone="warn">IC incoerente</Badge>
                              </span>
                            )}
                          </>
                        ) : (
                          "indisponível"
                        )}
                      </td>
                      <td className="py-2 text-right text-ink-2">{row.part ? count(row.part) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </Card>
    </section>
  );
}
