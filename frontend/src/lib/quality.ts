import type { QualityFailure, QualityKpi, QualityReport } from "./api";

/** KPIs where a smaller number is better (errors); for the others a bigger number is better. */
const LOWER_IS_BETTER = new Set(["out_of_scope_answered", "false_refusal"]);

export interface KpiDelta {
  change: number;
  /** True when the change is an improvement, false when it is a regression, null when it is (almost) zero. */
  good: boolean | null;
}

const key = (kpi: QualityKpi) => `${kpi.dataset}:${kpi.id}`;

/** Change of a KPI against the previous report (same id and dataset); null when there is nothing to compare. */
export function kpiDelta(kpi: QualityKpi, previous: QualityReport | null): KpiDelta | null {
  const before = previous?.kpis.find((item) => key(item) === key(kpi));
  if (!before) return null;
  const change = kpi.value - before.value;
  if (Math.abs(change) < 0.0005) return { change: 0, good: null };
  return { change, good: LOWER_IS_BETTER.has(kpi.id) ? change < 0 : change > 0 };
}

/** Names of the inputs (question sets) whose file hash differs from the previous report. New inputs count as changed. */
export function changedInputs(report: QualityReport, previous: QualityReport | null): string[] {
  if (!previous) return [];
  const before = new Map(previous.inputs.filter((input) => !input.skipped).map((input) => [input.name, input.sha256]));
  return report.inputs
    .filter((input) => !input.skipped && before.has(input.name) && before.get(input.name) !== input.sha256)
    .map((input) => input.name);
}

export function failureCategories(failures: QualityFailure[]): { category: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const failure of failures) counts.set(failure.category, (counts.get(failure.category) ?? 0) + 1);
  return [...counts].map(([category, count]) => ({ category, count })).sort((a, b) => b.count - a.count || a.category.localeCompare(b.category));
}

export const filterFailures = (failures: QualityFailure[], category: string | null) =>
  category ? failures.filter((failure) => failure.category === category) : failures;

export const shortHash = (hash: string) => hash.slice(0, 12);

export const REASON_TEXT: Record<string, string> = {
  refused_by_relevance: "Recusada por relevância baixa",
  page_not_in_top_k: "Página certa fora do top-k",
  answer_lacks_terms: "Resposta sem os termos esperados",
  answered_out_of_scope: "Respondeu fora do escopo",
  wrong_evidence: "Evidência errada",
  not_as_wanted: "Resultado diferente do esperado",
};

export const CATEGORY_TEXT: Record<string, string> = {
  manual: "Manual",
  out_of_scope: "Fora do escopo",
  not_technical: "Não técnica",
  non_technical: "Não técnica",
  other_product: "Outro produto",
  rewrite: "Reescrita",
  standalone: "Independente",
  near_domain: "Domínio próximo",
  ambiguous: "Ambígua",
  device: "Dispositivo",
  short: "Curta",
};

export const DATASET_TEXT: Record<string, string> = { internal65: "Interno (65)", holdout90: "Holdout (90)" };
