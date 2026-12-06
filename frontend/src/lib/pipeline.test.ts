import { describe, expect, it } from "vitest";

import type { ChatResponse } from "./api";
import { chatSteps, tokenize } from "./pipeline";

const answered: ChatResponse = {
  status: "answered",
  answer: "Press RESET for 10 seconds [page 10].",
  category: "Technical Support",
  confidence: 0.4,
  sources: [{ source: "manual.pdf", page: 10, excerpt: "…", score: 0.51 }],
  routing: { to_rag: true, reason: "classifier", best_score: 0.51 },
  guardrails: { blocked: false, reason: null, pii_masked: ["EMAIL"], flags: ["INPUT_PII_MASKED"] },
};

const states = (steps: ReturnType<typeof chatSteps>) => steps.map((step) => step.state).join(" ");

describe("chatSteps", () => {
  it("lights every step of an answered question and flags masked PII", () => {
    const steps = chatSteps(200, answered);
    expect(states(steps)).toBe("ok ok warn ok ok ok ok ok");
    expect(steps[2].note).toContain("e-mail");
  });

  it("stops at the input guardrail on 400", () => {
    const body = { ...answered, status: "blocked" as const, routing: null, sources: [] };
    body.guardrails = { blocked: true, reason: "INPUT_PROMPT_INJECTION", pii_masked: [], flags: [] };
    expect(states(chatSteps(400, body))).toBe("ok bad skip skip skip skip skip skip");
    expect(chatSteps(400, body)[1].note).toBe("Tentativa de prompt injection");
  });

  it("stops at validation on 422 and 429", () => {
    expect(states(chatSteps(422, { detail: [{ msg: "x" }] }))).toBe("bad skip skip skip skip skip skip skip");
    expect(chatSteps(429, { detail: "Muitas requisições" })[0].note).toContain("429");
  });

  it("routes a non-technical ticket without the RAG", () => {
    const body = { ...answered, status: "routed" as const, sources: [], routing: { to_rag: false, reason: "not_technical" as const, best_score: 0.1 } };
    expect(states(chatSteps(200, body))).toBe("ok ok warn ok warn skip skip skip");
  });

  it("refuses out-of-scope questions before the LLM", () => {
    const body = { ...answered, status: "out_of_scope" as const, sources: [] };
    expect(states(chatSteps(200, body))).toBe("ok ok warn ok ok warn skip skip");
  });

  it("marks an answer withheld by the output guardrail", () => {
    const body = { ...answered, status: "blocked" as const };
    body.guardrails = { blocked: true, reason: "OUTPUT_PROMPT_LEAK", pii_masked: [], flags: [] };
    expect(chatSteps(200, body)[7]).toMatchObject({ state: "bad", note: "Vazamento de instruções na saída" });
  });

  it("marks the LLM and the output when the LLM refuses the whole message", () => {
    const body = { ...answered, status: "blocked" as const };
    body.guardrails = { blocked: true, reason: "OUTPUT_POLICY_REFUSAL", pii_masked: [], flags: [] };
    const steps = chatSteps(200, body);
    expect(steps[6]).toMatchObject({ state: "bad", note: "Recusou a mensagem inteira" });
    expect(steps[7]).toMatchObject({ state: "bad", note: "LLM recusou: tema proibido" });
  });

  it("shows the LLM as the failing step on 503", () => {
    expect(chatSteps(503, { detail: "LLM não configurado" })[6].state).toBe("bad");
  });

  it("shows the RAG as unavailable when the manual index is not loaded", () => {
    const steps = chatSteps(503, { detail: "/chat indisponível: RAG desativado." });
    expect(states(steps)).toBe("ok skip skip skip skip bad skip skip");
  });
});

describe("tokenize", () => {
  it("splits words and page citations", () => {
    expect(tokenize("Hold RESET [page 10].")).toEqual([
      { kind: "word", text: "Hold" },
      { kind: "word", text: "RESET" },
      { kind: "cite", page: 10 },
      { kind: "word", text: "." },
    ]);
  });

  it("turns markdown lists into bullets and drops bold markers", () => {
    const tokens = tokenize("To fix:\n* **Restart** the modem [page 12].");
    expect(tokens).toContainEqual({ kind: "break" });
    expect(tokens).toContainEqual({ kind: "word", text: "•" });
    expect(tokens).toContainEqual({ kind: "word", text: "Restart" });
  });

  it("keeps markup as plain words", () => {
    expect(tokenize("<img src=x onerror=alert(1)>")[0]).toEqual({ kind: "word", text: "<img" });
  });
});
