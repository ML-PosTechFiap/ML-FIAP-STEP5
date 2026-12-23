import { describe, expect, it } from "vitest";

import type { ChatResponse } from "./api";
import { buildHistory, interpretedAs, MAX_HISTORY_CHARS, MAX_HISTORY_TURNS, type Turn } from "./history";
import { MAX_CHARS, signed } from "./labels";

const body = (over: Partial<ChatResponse> = {}): ChatResponse => ({
  status: "answered",
  answer: "Hold RESET for 10 seconds [page 10].",
  category: "Technical Support",
  confidence: 0.4,
  sources: [],
  routing: null,
  guardrails: { blocked: false, reason: null, pii_masked: [], flags: [] },
  ...over,
});
const turn = (question: string, over: Partial<ChatResponse> = {}, code = 200): Turn => ({ question, reply: { code, body: body(over) } });

describe("buildHistory", () => {
  it("keeps the last 3 answered turns, oldest first", () => {
    const turns = ["a", "b", "c", "d", "e"].map((q) => turn(q, { answer: `answer ${q}` }));
    const history = buildHistory(turns);
    expect(MAX_HISTORY_TURNS).toBe(3);
    expect(history).toEqual([
      { question: "c", answer: "answer c" },
      { question: "d", answer: "answer d" },
      { question: "e", answer: "answer e" },
    ]);
  });

  it("skips turns still running, failed, blocked, empty or over the size limit", () => {
    const turns: Turn[] = [
      { question: "pending", reply: null },
      turn("rate limited", {}, 429),
      { question: "validation", reply: { code: 422, body: { detail: [{ msg: "x" }] } } },
      turn("blocked", { status: "blocked" }),
      turn("no answer", { answer: "  " }),
      turn("   "),
      turn("x".repeat(MAX_CHARS + 1)),
      turn("  good  "),
    ];
    expect(buildHistory(turns)).toEqual([{ question: "good", answer: "Hold RESET for 10 seconds [page 10]." }]);
  });

  it("cuts a long answer to the schema limit and keeps the question as typed", () => {
    const [item] = buildHistory([turn("q", { answer: "a".repeat(MAX_HISTORY_CHARS + 500) })]);
    expect(item.answer).toHaveLength(MAX_HISTORY_CHARS);
    expect(item.question).toBe("q");
    expect(MAX_HISTORY_CHARS).toBe(2000);
  });

  it("is empty for a new conversation", () => {
    expect(buildHistory([])).toEqual([]);
  });
});

describe("interpretedAs", () => {
  it("shows the rewritten question only when it differs from what was typed", () => {
    expect(interpretedAs("and the 5 GHz one?", body({ resolved_question: "How do I set up the 5 GHz network?" }))).toBe(
      "How do I set up the 5 GHz network?",
    );
    expect(interpretedAs("How do I  reset?", body({ resolved_question: "how do i reset?" }))).toBeNull();
  });

  it("is hidden while the API does not send resolved_question", () => {
    expect(interpretedAs("anything", body())).toBeNull();
    expect(interpretedAs("anything", body({ resolved_question: "  " }))).toBeNull();
  });
});

describe("signed", () => {
  it("never shows a negative zero", () => {
    expect(signed(-0.0002)).toBe("0,000");
    expect(signed(0)).toBe("0,000");
    expect(signed(-0)).toBe("0,000");
    expect(signed(0.0004)).toBe("0,000");
  });

  it("keeps the sign of real changes", () => {
    expect(signed(0.0123)).toBe("+0,012");
    expect(signed(-0.0123)).toBe("-0,012");
    expect(signed(-0.0006)).toBe("-0,001");
  });
});
