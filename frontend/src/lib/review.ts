import type { FailureGroup, FailureType } from "./api";
import type { Tone } from "./labels";

// Same order as the table in docs/revisao-de-falhas.md (priority = weight).
export const FAILURE_TYPES: { id: FailureType; label: string; tone: Tone; hint: string }[] = [
  { id: "injection_blocked", label: "Injeção bloqueada", tone: "bad", hint: "Guardrail barrou uma tentativa de prompt injection" },
  { id: "negative_vote", label: "Voto negativo", tone: "bad", hint: "Pessoa votou 👎 na resposta" },
  { id: "low_groundedness", label: "Pouca fundamentação", tone: "warn", hint: "Resposta sem apoio suficiente no manual" },
  { id: "out_of_scope_high_confidence", label: "Fora do escopo com confiança", tone: "warn", hint: "Recusada como fora do escopo, mas com confiança alta" },
  { id: "low_evidence", label: "Pouca evidência", tone: "info", hint: "Trecho do manual abaixo do limiar de relevância" },
  { id: "latency_over_budget", label: "Latência acima do orçamento", tone: "info", hint: "Tempo total acima do orçamento (logs reais: calibre antes)" },
];

const BY_ID = new Map(FAILURE_TYPES.map((type) => [type.id, type]));

export const typeLabel = (id: string) => BY_ID.get(id as FailureType)?.label ?? id;
export const typeTone = (id: string): Tone => BY_ID.get(id as FailureType)?.tone ?? "info";

export const VOTE_REASON_TEXT: Record<string, string> = {
  incorrect: "Incorreta",
  incomplete: "Incompleta",
  not_in_manual: "Não está no manual",
  off_topic: "Fora do assunto",
  other: "Outro",
};

/** Summary rows for the types the API sent, in table order; unknown types go last. */
export function summaryRows(byType: Partial<Record<string, number>> | undefined): { id: string; label: string; count: number }[] {
  const entries = Object.entries(byType ?? {}).filter(([, count]) => typeof count === "number");
  const known = FAILURE_TYPES.filter((type) => entries.some(([id]) => id === type.id));
  const unknown = entries.filter(([id]) => !BY_ID.has(id as FailureType));
  return [
    ...known.map((type) => ({ id: type.id, label: type.label, count: byType![type.id] as number })),
    ...unknown.map(([id, count]) => ({ id, label: id, count: count as number })),
  ];
}

/** Group signature: type, category, status and reason. It is what the screen shows when the question is null. */
export function groupSignature(group: Pick<FailureGroup, "type" | "category" | "status" | "reason">): string {
  return [typeLabel(group.type), group.category, group.status, group.reason].filter((part): part is string => Boolean(part)).join(" · ");
}

/** The question text, or the signature when the log had none. */
export const groupTitle = (group: FailureGroup) => group.question_masked || groupSignature(group);

/** Why there is no question text: the API hides it (text_included false), or the log never had it. */
export const HIDDEN_BY_API = "texto oculto pela API (FAILURE_QUEUE_INCLUDE_TEXT=1 para exibir)";
export const NOT_IN_LOG = "o log não tem o texto da pergunta";
export const noTextReason = (textIncluded?: boolean) => (textIncluded === false ? HIDDEN_BY_API : NOT_IN_LOG);

export const exampleTitle = (example: { question_masked?: string | null }, textIncluded?: boolean) =>
  example.question_masked || (textIncluded === false ? `Sem texto: ${HIDDEN_BY_API}. Só a referência.` : "Sem texto da pergunta (só a referência)");

/** Defensive read: a group with missing optional lists never blanks the screen. */
export function withGroupDefaults(group: FailureGroup): FailureGroup {
  return { ...group, also_types: group.also_types ?? [], vote_reasons: group.vote_reasons ?? {}, examples: group.examples ?? [] };
}

/** Warn when the API says it included text (text_included), or, as a fallback, when any group or example carries it. */
export const showTextWarning = (queue: { text_included?: boolean; groups: FailureGroup[] }) =>
  queue.text_included === true || hasQuestionText(queue.groups ?? []);

export const hasQuestionText = (groups: FailureGroup[]) =>
  groups.some((group) => Boolean(group.question_masked) || (group.examples ?? []).some((example) => Boolean(example.question_masked)));
