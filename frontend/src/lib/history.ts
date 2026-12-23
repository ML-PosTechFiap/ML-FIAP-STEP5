// Conversation memory sent with each question (contract of /chat from P2: history = [{question, answer}], at most 3).

import type { ChatResponse, ErrorBody, HistoryTurn } from "./api";
import { MAX_CHARS } from "./labels";

export const MAX_HISTORY_TURNS = 3;
/** Per text of a turn: the limit of the /chat schema (MAX_HISTORY_CHARS, PR #16). Longer answers are cut. */
export const MAX_HISTORY_CHARS = 2000;

export interface Turn {
  question: string;
  reply: { code: number; body: ChatResponse | ErrorBody } | null;
}

/**
 * The last answered exchanges, oldest first. Turns that got no usable answer (still running, errors, blocked by a
 * guardrail, a question over the size limit) are left out: they would only add noise or fail validation.
 */
export function buildHistory(turns: Turn[]): HistoryTurn[] {
  const usable: HistoryTurn[] = [];
  for (const { question, reply } of turns) {
    if (!reply || reply.code !== 200 || !("guardrails" in reply.body)) continue;
    const answer = reply.body.answer.trim().slice(0, MAX_HISTORY_CHARS).trimEnd();
    if (reply.body.status === "blocked" || !answer || !question.trim() || question.trim().length > MAX_CHARS) continue;
    usable.push({ question: question.trim(), answer });
  }
  return usable.slice(-MAX_HISTORY_TURNS);
}

/** "interpretado como": only when the API rewrote the question into something different from what was typed. */
export function interpretedAs(sent: string | undefined, body: ChatResponse): string | null {
  const resolved = body.resolved_question?.trim();
  if (!resolved) return null;
  const same = (text: string) => text.trim().replace(/\s+/g, " ").toLowerCase();
  return sent !== undefined && same(resolved) === same(sent) ? null : resolved;
}
