// Pure logic of the page (tested in pipeline.test.ts): which pipeline steps ran for a response, and how an
// answer is split into words and page citations. No DOM here.

import type { ChatResponse, ErrorBody } from "./api";
import { REASON_LABEL, ROUTING_LABEL, dec, pct, piiList } from "./labels";

export type StepId = "validation" | "input" | "pii" | "triage" | "routing" | "rag" | "llm" | "output";
export type StepState = "idle" | "run" | "ok" | "warn" | "bad" | "skip";

export interface StepDef {
  id: StepId;
  title: string;
  detail: string;
}

export interface StepView {
  id: StepId;
  state: StepState;
  note: string;
}

export const STEPS: StepDef[] = [
  { id: "validation", title: "Validação", detail: "Pydantic · 1 a 1000 caracteres" },
  { id: "input", title: "Guardrail de entrada", detail: "Prompt injection e temas proibidos" },
  { id: "pii", title: "Privacidade (LGPD)", detail: "Mascara e-mail, CPF, cartão, telefone" },
  { id: "triage", title: "Triagem", detail: "Classificador champion registrado no MLflow" },
  { id: "routing", title: "Roteamento", detail: "Técnico vai ao RAG, o resto à fila" },
  { id: "rag", title: "Busca no manual", detail: "FAISS + BM25 e barreira de evidência" },
  { id: "llm", title: "LLM", detail: "Responde só com os trechos do PDF" },
  { id: "output", title: "Guardrail de saída", detail: "Vazamento de instruções e dados pessoais" },
];

const ORDER = STEPS.map((step) => step.id);

function build(states: Partial<Record<StepId, [StepState, string]>>, rest: StepState = "skip"): StepView[] {
  return ORDER.map((id) => {
    const value = states[id];
    if (value) return { id, state: value[0], note: value[1] };
    return { id, state: rest, note: rest === "skip" ? "Não executado" : "" };
  });
}

export const idleSteps = (): StepView[] => build({}, "idle");
export const runningSteps = (): StepView[] => build({}, "run");

/** Which steps ran, and how, for an HTTP code and body of POST /chat. */
export function chatSteps(code: number, body: ChatResponse | ErrorBody | null): StepView[] {
  if (code === 422) return build({ validation: ["bad", "Recusada (422)"] });
  if (code === 429) return build({ validation: ["bad", "Limite por minuto (429)"] });
  if (code === 503 && body && "detail" in body && String(body.detail).startsWith("/chat indisponível")) {
    // The RAG (manual index) is not loaded: the API refuses before triage (api/dependencies/chat.py).
    return build({ validation: ["ok", "Válida"], rag: ["bad", "RAG indisponível (503)"] });
  }
  if (code === 503) {
    return build({
      validation: ["ok", "Válida"],
      input: ["ok", "Nada suspeito"],
      pii: ["ok", "Verificada"],
      triage: ["ok", "Técnica"],
      routing: ["ok", "Para o RAG"],
      rag: ["ok", "Trechos encontrados"],
      llm: ["bad", "LLM indisponível (503)"],
    });
  }
  if (!body || !("guardrails" in body)) return build({ validation: ["bad", `Erro ${code}`] });

  const guard = body.guardrails;
  if (code === 400) {
    return build({ validation: ["ok", "Válida"], input: ["bad", REASON_LABEL[guard.reason ?? ""] ?? "Bloqueada"] });
  }

  const pii = guard.pii_masked;
  const base: Partial<Record<StepId, [StepState, string]>> = {
    validation: ["ok", "Válida"],
    input: ["ok", "Nada suspeito"],
    pii: pii.length ? ["warn", `Mascarado: ${piiList(pii)}`] : ["ok", "Nada a mascarar"],
    triage: ["ok", body.category ? `${body.category} · ${pct(body.confidence)}` : "Classificada"],
  };
  const routing = body.routing;
  if (!routing || !routing.to_rag) return build({ ...base, routing: ["warn", "Encaminhada à fila"] });

  base.routing = ["ok", ROUTING_LABEL[routing.reason]];
  if (body.status === "out_of_scope") return build({ ...base, rag: ["warn", "Sem evidência no manual"] });

  base.rag = ["ok", `${body.sources.length} trecho(s) · melhor ${dec(routing.best_score)}`];
  base.llm = ["ok", body.status === "not_found" ? "Disse que não achou" : "Respondeu"];
  if (guard.reason === "OUTPUT_POLICY_REFUSAL") base.llm = ["bad", "Recusou a mensagem inteira"];
  if (body.status === "blocked") base.output = ["bad", REASON_LABEL[guard.reason ?? ""] ?? "Resposta retida"];
  else if (guard.flags.includes("OUTPUT_PII_MASKED")) base.output = ["warn", "Dado pessoal mascarado"];
  else base.output = ["ok", "Aprovada"];
  return build(base);
}

export type Token = { kind: "word"; text: string } | { kind: "cite"; page: number } | { kind: "break" };

/**
 * Splits an answer into words, page citations and line breaks. LLM markdown is reduced to plain text:
 * list markers become bullets and bold markers are dropped. Nothing here is ever treated as HTML.
 */
export function tokenize(answer: string): Token[] {
  const plain = answer
    .replace(/\r/g, "")
    .replace(/^[ \t]*[*-][ \t]+/gm, "• ")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  const tokens: Token[] = [];
  plain.split(/(\n)/).forEach((line) => {
    if (line === "\n") {
      tokens.push({ kind: "break" });
      return;
    }
    for (const part of line.split(/(\[page \d+\])/)) {
      const cite = /^\[page (\d+)\]$/.exec(part);
      if (cite) tokens.push({ kind: "cite", page: Number(cite[1]) });
      else for (const word of part.split(/\s+/).filter(Boolean)) tokens.push({ kind: "word", text: word });
    }
  });
  return tokens;
}
