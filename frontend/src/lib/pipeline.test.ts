import { afterEach, describe, expect, it, vi } from "vitest";

import { api, isHistoryRejected, type ChatResponse } from "./api";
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

describe("chatSteps with the P2 contract (history and resolved_question)", () => {
  it("ignores resolved_question: the steps depend on the outcome only", () => {
    const rewritten = { ...answered, resolved_question: "How do I factory reset the router?" };
    expect(states(chatSteps(200, rewritten))).toBe(states(chatSteps(200, answered)));
  });
});

describe("api.chat history (mocked /chat)", () => {
  afterEach(() => vi.unstubAllGlobals());

  const reply = (code: number, body: unknown) =>
    ({ status: code, json: async () => body, headers: new Headers({ "X-Request-ID": "req-1" }) }) as Response;

  it("sends history only when there is one, and exposes the request id", async () => {
    const calls: { question: string; history?: unknown }[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      calls.push(JSON.parse(String(init.body)));
      return reply(200, answered);
    });
    const history = [{ question: "q1", answer: "a1" }];
    expect((await api.chat("first")).requestId).toBe("req-1");
    await api.chat("second", history);
    expect(calls).toEqual([{ question: "first" }, { question: "second", history }]);
  });

  it("keeps sending history after a 422 that is not about the history field", async () => {
    const calls: Record<string, unknown>[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      calls.push(JSON.parse(String(init.body)));
      return reply(422, { detail: [{ type: "string_too_long", loc: ["body", "history", 0, "answer"], msg: "too long" }] });
    });
    const history = [{ question: "q1", answer: "a1" }];
    expect((await api.chat("x", history)).code).toBe(422);
    expect(calls).toHaveLength(1); // no retry without history
    await api.chat("y", history);
    expect(calls.at(-1)).toEqual({ question: "y", history });
  });

  it("falls back to no history when the API still forbids the field", async () => {
    const calls: Record<string, unknown>[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      const payload = JSON.parse(String(init.body));
      calls.push(payload);
      return payload.history
        ? reply(422, { detail: [{ type: "extra_forbidden", loc: ["body", "history"], msg: "Extra inputs are not permitted" }] })
        : reply(200, answered);
    });
    const result = await api.chat("follow-up", [{ question: "q1", answer: "a1" }]);
    expect(result.code).toBe(200);
    expect(calls).toHaveLength(2);
    await api.chat("another", [{ question: "q1", answer: "a1" }]); // remembered: no new attempt with history
    expect(calls.at(-1)).toEqual({ question: "another" });
  });

  it("recognises only a 422 about history", () => {
    const forbidden = { type: "extra_forbidden", loc: ["body", "history"], msg: "x" };
    expect(isHistoryRejected(422, { detail: [forbidden] })).toBe(true);
    expect(isHistoryRejected(422, { detail: [{ loc: ["body", "history"], msg: "x" }] })).toBe(false); // no type
    expect(isHistoryRejected(422, { detail: [{ ...forbidden, type: "string_too_long" }] })).toBe(false);
    expect(isHistoryRejected(422, { detail: [{ ...forbidden, loc: ["body", "history", 0, "answer"] }] })).toBe(false);
    expect(isHistoryRejected(422, { detail: [{ type: "extra_forbidden", loc: ["body", "other"], msg: "x" }] })).toBe(false);
    expect(isHistoryRejected(422, { detail: [{ loc: ["body", "question"], msg: "x" }] })).toBe(false);
    expect(isHistoryRejected(200, { detail: [{ loc: ["body", "history"] }] })).toBe(false);
    expect(isHistoryRejected(422, { detail: "texto" })).toBe(false);
  });

  it("sends only id, vote and reason code to /feedback", async () => {
    let sent: unknown;
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      sent = JSON.parse(String(init.body));
      return reply(200, { status: "recorded" });
    });
    await api.feedback("req-1", "down", "incomplete");
    expect(sent).toEqual({ request_id: "req-1", vote: "down", reason: "incomplete" });
    await api.feedback("req-1", "up");
    expect(sent).toEqual({ request_id: "req-1", vote: "up" });
  });
});
