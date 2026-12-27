// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { FailureGroup, FailureQueue } from "../lib/api";
import { groupSignature, groupTitle, hasQuestionText, showTextWarning, summaryRows } from "../lib/review";
import { ReviewView } from "./ReviewView";

const withText: FailureGroup = {
  group_id: "aaa111",
  type: "negative_vote",
  count: 20,
  impact: 80,
  also_types: ["low_evidence"],
  category: "Technical Support",
  status: "answered",
  reason: null,
  vote_reasons: { incorrect: 12, off_topic: 8 },
  question_masked: "How do I reset my router? contact [EMAIL]",
  question_sha256: "a".repeat(64),
  first_ts: "2026-01-01T00:00:01+00:00",
  last_ts: "2026-01-01T00:00:20+00:00",
  examples: [{ ref: "ref1111", question_masked: "reset router [EMAIL]", question_sha256: "a".repeat(64) }],
};

const noText: FailureGroup = {
  ...withText,
  group_id: "bbb222",
  type: "injection_blocked",
  count: 30,
  impact: 150,
  also_types: [],
  category: "Billing",
  status: "blocked",
  reason: "INPUT_PROMPT_INJECTION",
  vote_reasons: {},
  question_masked: null,
  question_sha256: null,
  examples: [{ ref: "ref2222", question_masked: null, question_sha256: null }],
};

// Default API (no FAILURE_QUEUE_INCLUDE_TEXT): the text keys are absent, not null.
const stripText = (group: FailureGroup): FailureGroup => {
  const { question_masked: _q, question_sha256: _h, ...rest } = group;
  return { ...rest, examples: group.examples.map(({ ref }) => ({ ref })) };
};

const queue: FailureQueue = {
  schema_version: 1,
  available: true,
  text_included: true,
  summary: {
    lines_skipped: 0,
    interactions: 201,
    votes_without_chat_line: 1,
    flagged: 50,
    groups: 2,
    by_type: { injection_blocked: 30, negative_vote: 20 },
  },
  groups: [noText, withText],
};

const noTextQueue: FailureQueue = { ...queue, text_included: false, groups: [stripText(withText), stripText(noText)] };

const unavailable: FailureQueue = { schema_version: 1, available: false, summary: null, groups: [] };

function respond(code: number, body: unknown) {
  const fetchMock = vi.fn(async () => new Response(JSON.stringify(body), { status: code }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(cleanup);

describe("review helpers", () => {
  it("falls back to the group signature when the question is null", () => {
    expect(groupTitle(withText)).toBe(withText.question_masked);
    expect(groupTitle(noText)).toBe(groupSignature(noText));
    expect(groupSignature(noText)).toBe("Injeção bloqueada · Billing · blocked · INPUT_PROMPT_INJECTION");
  });
  it("detects text in groups or only in examples", () => {
    expect(hasQuestionText([withText])).toBe(true);
    expect(hasQuestionText([stripText(withText)])).toBe(false);
    expect(hasQuestionText([{ ...stripText(noText), examples: [{ ref: "r", question_masked: "x" }] }])).toBe(true);
  });
  it("warns on text_included, with presence as the fallback", () => {
    expect(showTextWarning({ text_included: true, groups: [stripText(withText)] })).toBe(true);
    expect(showTextWarning({ text_included: false, groups: [stripText(withText)] })).toBe(false);
    expect(showTextWarning({ groups: [withText] })).toBe(true); // older API: no flag, text present
    expect(showTextWarning({ text_included: false, groups: [withText] })).toBe(true); // flag false but text present: still warn
  });
  it("orders the summary by type priority and keeps unknown types last", () => {
    const rows = summaryRows({ low_evidence: 3, mystery: 1, injection_blocked: 5 });
    expect(rows.map((row) => row.id)).toEqual(["injection_blocked", "low_evidence", "mystery"]);
    expect(summaryRows(undefined)).toEqual([]);
  });
});

describe("ReviewView", () => {
  it("shows loading, then the summary by type and the groups with all fields", async () => {
    const fetchMock = respond(200, queue);
    render(<ReviewView />);
    expect(screen.getByRole("status").textContent).toMatch(/Carregando/);
    const totals = await screen.findByRole("list", { name: "Falhas por tipo" });
    expect(within(totals).getAllByRole("listitem")).toHaveLength(2);
    expect(within(totals).getByText("30")).toBeTruthy();
    const groups = within(screen.getByRole("list", { name: "Grupos de falha" })).getAllByRole("listitem", { hidden: false });
    const first = groups[0];
    expect(within(first).getByText("Injeção bloqueada")).toBeTruthy();
    expect(within(first).getByText(/30 ocorrências/)).toBeTruthy();
    expect(within(first).getByText(/impacto 150/)).toBeTruthy();
    expect(within(first).getByText("Billing")).toBeTruthy();
    expect(within(first).getByText("blocked")).toBeTruthy();
    expect(within(first).getByText("Tentativa de prompt injection")).toBeTruthy();
    expect(first.querySelectorAll("time")).toHaveLength(2);
    expect(screen.getByText(/Incorreta \(12\)/)).toBeTruthy();
    expect(fetchMock).toHaveBeenCalledWith("/review/failures", undefined);
  });

  it("shows the signature, not a blank, when question_masked is null, and the masked text when present", async () => {
    respond(200, queue);
    render(<ReviewView />);
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(screen.getByText(/Injeção bloqueada · Billing · blocked · INPUT_PROMPT_INJECTION/)).toBeTruthy();
    expect(screen.getByText(/o log não tem o texto da pergunta/)).toBeTruthy();
    expect(screen.getByText("How do I reset my router? contact [EMAIL]")).toBeTruthy();
  });

  it("treats absent text keys like null: signature, no warning, examples by ref", async () => {
    respond(200, noTextQueue);
    render(<ReviewView />);
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(screen.getByText(/Injeção bloqueada · Billing · blocked · INPUT_PROMPT_INJECTION/)).toBeTruthy();
    expect(screen.getByText(/Voto negativo · Technical Support · answered/)).toBeTruthy();
    expect(screen.queryByText(/não garantidamente anonimizado/)).toBeNull();
    expect(screen.getAllByText(/texto oculto pela API \(FAILURE_QUEUE_INCLUDE_TEXT=1 para exibir\)/).length).toBe(2);
    expect(screen.queryByText(/o log não tem o texto da pergunta/)).toBeNull();
    fireEvent.click(screen.getAllByRole("button", { name: /Exemplos \(1\)/ })[0]);
    expect(screen.getByText(/Sem texto: texto oculto pela API/)).toBeTruthy();
    expect(groupTitle(stripText(withText))).toBe(groupSignature(withText));
  });

  it("warns on text_included:true even when no group carries text", async () => {
    respond(200, { ...noTextQueue, text_included: true });
    render(<ReviewView />);
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(screen.getByRole("note").textContent).toMatch(/não garantidamente anonimizado/);
  });

  it("warns that the text is not guaranteed anonymized when it comes", async () => {
    respond(200, queue);
    render(<ReviewView />);
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(screen.getByRole("note").textContent).toMatch(/não garantidamente anonimizado/);
  });

  it("expands and collapses the examples", async () => {
    respond(200, queue);
    render(<ReviewView />);
    await screen.findByRole("list", { name: "Grupos de falha" });
    const toggles = screen.getAllByRole("button", { name: /Exemplos \(1\)/ });
    expect(toggles[1].getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("reset router [EMAIL]")).toBeNull();
    fireEvent.click(toggles[1]);
    expect(toggles[1].getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("reset router [EMAIL]")).toBeTruthy();
    fireEvent.click(toggles[0]);
    expect(screen.getByText(/Sem texto da pergunta/)).toBeTruthy();
    fireEvent.click(toggles[1]);
    expect(screen.queryByText("reset router [EMAIL]")).toBeNull();
  });

  it("shows a clear empty state when the API says available:false", async () => {
    respond(200, unavailable);
    render(<ReviewView />);
    expect(await screen.findByText("Ainda não há fila de revisão")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toMatch(/failure_queue\.json/);
    expect(screen.queryByRole("list", { name: "Grupos de falha" })).toBeNull();
  });

  it("uses the log phrase only when text_included is true and the field is null", async () => {
    respond(200, queue);
    render(<ReviewView />);
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(screen.getByText(/o log não tem o texto da pergunta/)).toBeTruthy();
    expect(screen.queryByText(/texto oculto pela API/)).toBeNull();
    fireEvent.click(screen.getAllByRole("button", { name: /Exemplos \(1\)/ })[0]);
    expect(screen.getByText(/Sem texto da pergunta/)).toBeTruthy();
  });

  it("retries on 401 with the same token, on 503 and on network error, counting attempts", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response("{}", { status: 503 }))
      .mockRejectedValueOnce(new Error("down"))
      .mockResolvedValueOnce(new Response("{}", { status: 401 }))
      .mockResolvedValueOnce(new Response("{}", { status: 401 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(queue), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    render(<ReviewView />);
    await screen.findByText(/Revisão indisponível \(503\)/);
    expect(screen.getByText("Tentativa 1")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Tentar de novo" }));
    await screen.findByText(/Não foi possível falar com a API/);
    expect(screen.getByText("Tentativa 2")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Tentar de novo" }));
    await screen.findByLabelText("Token");
    fireEvent.change(screen.getByLabelText("Token"), { target: { value: "same" } });
    fireEvent.click(screen.getByRole("button", { name: "Entrar" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(4));
    await screen.findByText(/Token recusado/);
    fireEvent.click(screen.getByRole("button", { name: "Tentar de novo" }));
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(fetchMock).toHaveBeenCalledTimes(5);
    expect(fetchMock).toHaveBeenLastCalledWith("/review/failures", { headers: { Authorization: "Bearer same" } });
  });

  it("names FAILURE_QUEUE_PATH/DIR in the empty state", async () => {
    respond(200, unavailable);
    render(<ReviewView />);
    await screen.findByText("Ainda não há fila de revisão");
    expect(screen.getByRole("status").textContent).toMatch(/FAILURE_QUEUE_PATH.*FAILURE_QUEUE_DIR/);
  });

  it("asks for the token on 401, sends it as a bearer header and loads the queue", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Unauthorized" }), { status: 401 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(queue), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    render(<ReviewView />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/401/);
    fireEvent.change(screen.getByLabelText("Token"), { target: { value: "s3cret" } });
    fireEvent.click(screen.getByRole("button", { name: "Entrar" }));
    await screen.findByRole("list", { name: "Grupos de falha" });
    expect(fetchMock).toHaveBeenLastCalledWith("/review/failures", { headers: { Authorization: "Bearer s3cret" } });
  });

  it("says the token was refused when the second try is also 401", async () => {
    respond(401, { detail: "Unauthorized" });
    render(<ReviewView />);
    await screen.findByRole("alert");
    fireEvent.change(screen.getByLabelText("Token"), { target: { value: "wrong" } });
    fireEvent.click(screen.getByRole("button", { name: "Entrar" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/Token recusado/));
  });

  it("explains a 503 (no METRICS_TOKEN on the server)", async () => {
    respond(503, { detail: "Metrics disabled" });
    render(<ReviewView />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/503/);
    expect(alert.textContent).toMatch(/METRICS_TOKEN/);
  });

  it("shows an alert when the API cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("down"))));
    render(<ReviewView />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/Não foi possível falar com a API/);
  });
});
