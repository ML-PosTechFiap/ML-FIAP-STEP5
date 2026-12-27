// Typed calls to the Support Copilot API (same origin). The contracts mirror api/schemas/*.py.

export type ChatStatus = "answered" | "not_found" | "routed" | "out_of_scope" | "blocked";
export type RoutingReason = "classifier" | "classifier_top2" | "manual_match" | "not_technical";

export interface Health {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  model_version: number | null;
  rag_ready: boolean;
  llm_configured: boolean;
  manual_chunks: number | null;
}

export interface Source {
  source: string;
  page: number;
  excerpt: string;
  score: number;
}

export interface Guardrails {
  blocked: boolean;
  reason: string | null;
  pii_masked: string[];
  flags: string[];
}

export interface Routing {
  to_rag: boolean;
  reason: RoutingReason;
  best_score: number | null;
}

export interface ChatResponse {
  status: ChatStatus;
  answer: string;
  category: string | null;
  confidence: number | null;
  sources: Source[];
  routing: Routing | null;
  guardrails: Guardrails;
  /** Question as the API understood it after using the history (P2). Absent until the API sends it. */
  resolved_question?: string;
}

/** One earlier exchange sent with the next question (at most MAX_HISTORY_TURNS, see lib/history.ts). */
export interface HistoryTurn {
  question: string;
  answer: string;
}

export type FeedbackVote = "up" | "down";
export type FeedbackReason = "incorrect" | "incomplete" | "not_in_manual" | "off_topic" | "other";

export interface FeedbackResponse {
  status: "recorded" | "duplicate" | "ignored";
}

export interface CategoryScore {
  category: string;
  probability: number;
}

export interface TriageResponse {
  category: string;
  confidence: number;
  alternatives: CategoryScore[];
  model_name: string;
  model_version: number | null;
}

/** FastAPI error body: a string (HTTPException) or a list of validation errors (422). */
export interface ErrorBody {
  detail: string | { msg?: string; loc?: (string | number)[] }[];
}

export interface DriftColumn {
  column: string;
  method: string;
  score: number;
  drifted: boolean;
}

export interface DriftPart {
  title: string;
  drifted_count: number;
  total_columns: number;
  dataset_drift: boolean;
  reference_scores: { accuracy: number; f1_macro: number };
  current_scores: { accuracy: number; f1_macro: number };
  columns: DriftColumn[];
}

export interface DriftSummary {
  sample_size: number;
  degradations: string[];
  main: DriftPart;
  control: DriftPart;
  reports: { degraded: boolean; control: boolean };
}

export interface QualityKpi {
  id: string;
  dataset: string;
  label: string;
  value: number;
  n: number;
  ci95: [number, number] | null;
  unit: string;
  target: { op: string; value: number } | null;
  status: "pass" | "fail" | "info";
}

export interface QualityInput {
  name: string;
  kind: string;
  file: string;
  sha256: string;
  n: number;
  skipped?: boolean;
}

export interface QualityFailure {
  id: string;
  dataset: string;
  category: string;
  question: string;
  reason: string;
  status: string;
  expected_page: number | null;
  detail: string;
}

export interface QualitySweepRow {
  threshold: number;
  false_refusal: number;
  correct_refusal: number | null;
  n_in_scope: number;
  n_out_of_scope: number;
}

export interface QualityReport {
  schema_version: string;
  is_sample: boolean;
  generated_at: string;
  /** The API validates these before serving; the screen still treats them as possibly absent. */
  inputs: QualityInput[];
  kpis: QualityKpi[];
  threshold_sweep: { dataset: string; current: number; rows: QualitySweepRow[] };
  failures: QualityFailure[];
  failure_reasons: string[];
}

export interface QualityResponse {
  report: QualityReport;
  previous: QualityReport | null;
}

export interface ClassifierRow {
  name: string;
  f1_macro: number;
  accuracy: number;
  technical_accuracy: number;
  cv_f1_macro_mean?: number;
  cv_f1_macro_std?: number;
  ece_before?: number;
  ece_after?: number;
  calibration_method?: string;
  evaluation?: ClassifierEvaluation;
}

/** A metric with its 95% bootstrap interval, as written by the report. */
export interface Interval {
  value: number;
  low: number;
  high: number;
}

export interface EvaluationPart {
  n: number;
  f1_macro: Interval;
  accuracy?: Interval;
  /** What the bootstrap resampled: whole groups of near-duplicates or single rows. */
  unit?: "group" | "row";
  n_groups?: number | null;
}

/** The external set may be missing: then `available` is false and there are no numbers. */
export type ExternalPart = { available: false } | ({ available: true } & EvaluationPart);

export interface ClassifierEvaluation {
  old_split: EvaluationPart;
  leak_free: EvaluationPart;
  hard_subset: EvaluationPart;
  external: ExternalPart;
}

export interface ClassifierClass {
  label: string;
  technical?: boolean;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ClassifierReport {
  schema_version: string;
  generated_at: string;
  n_train?: number;
  n_test?: number;
  baseline?: { name: string; f1_macro: number; technical_accuracy: number };
  champion_changed?: boolean;
  old_split_champion?: ClassifierRow;
  split?: { n_old_test?: number; n_hard_subset?: number; dedup_threshold?: number; groups_crossing_train_test?: number };
  champion: ClassifierRow;
  candidates: ClassifierRow[];
  per_class: ClassifierClass[];
  technical: { accuracy: number; f1_technical: number; f1_non_technical: number; confusion_matrix: number[][] };
  routing?: { top2_min_probability: number };
  near_duplicates?: { nearest_train_similarity: string; tickets: number; share: number; accuracy: number | null }[];
}

export interface ClassifierResponse {
  report: ClassifierReport;
  previous: ClassifierReport | null;
}

export type FailureType =
  | "injection_blocked"
  | "negative_vote"
  | "low_groundedness"
  | "out_of_scope_high_confidence"
  | "low_evidence"
  | "latency_over_budget";

export interface FailureExample {
  ref: string;
  /** Absent (not null) unless the API runs with FAILURE_QUEUE_INCLUDE_TEXT; treat absent and null alike. */
  question_masked?: string | null;
  question_sha256?: string | null;
}

export interface FailureGroup {
  group_id: string;
  type: FailureType;
  count: number;
  impact: number;
  also_types: FailureType[];
  category: string | null;
  status: string | null;
  reason: string | null;
  vote_reasons: Record<string, number>;
  /** Absent or null when there is no question text (default API, or a log without it): the group signature stands in. */
  question_masked?: string | null;
  question_sha256?: string | null;
  first_ts: string | null;
  last_ts: string | null;
  examples: FailureExample[];
}

export interface FailureSummary {
  lines_skipped: number;
  interactions: number;
  votes_without_chat_line: number;
  flagged: number;
  groups: number;
  by_type: Partial<Record<FailureType, number>>;
}

/** GET /review/failures. Without the precomputed file the API answers `available: false`, with no summary. */
export interface FailureQueue {
  schema_version: number;
  available: boolean;
  /** True when the API runs with FAILURE_QUEUE_INCLUDE_TEXT=1: question_masked may come, not guaranteed anonymized. */
  text_included?: boolean;
  summary: FailureSummary | null;
  groups: FailureGroup[];
}

export interface ApiResult<T> {
  code: number;
  body: T | ErrorBody;
  ms: number;
  /** Value of the X-Request-ID response header: what POST /feedback needs to vote on this answer. */
  requestId?: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<ApiResult<T>> {
  const started = performance.now();
  const response = await fetch(path, init);
  let body: T | ErrorBody;
  try {
    body = (await response.json()) as T | ErrorBody;
  } catch {
    body = { detail: `Resposta sem JSON (HTTP ${response.status}).` };
  }
  const requestId = response.headers.get("X-Request-ID") ?? undefined;
  return { code: response.status, body, ms: Math.round(performance.now() - started), requestId };
}

const json = (payload: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});

/** True only when the API says the `history` field itself is not allowed (422, type extra_forbidden, loc body.history).
 * Any other 422 (a bad turn inside history, a bad question) must not switch the memory off. */
export function isHistoryRejected(code: number, body: unknown): boolean {
  if (code !== 422 || typeof body !== "object" || body === null) return false;
  const detail = (body as ErrorBody).detail;
  if (!Array.isArray(detail)) return false;
  return detail.some((item) => {
    const { type, loc } = item as { type?: unknown; loc?: unknown };
    return type === "extra_forbidden" && Array.isArray(loc) && loc.length === 2 && loc[0] === "body" && loc[1] === "history";
  });
}

// Once an API has refused `history`, stop sending it for this page load: the next questions go without memory.
let historySupported = true;

async function chat(question: string, history: HistoryTurn[] = []): Promise<ApiResult<ChatResponse>> {
  if (!historySupported || history.length === 0) return request<ChatResponse>("/chat", json({ question }));
  const result = await request<ChatResponse>("/chat", json({ question, history }));
  if (!isHistoryRejected(result.code, result.body)) return result;
  historySupported = false;
  return request<ChatResponse>("/chat", json({ question }));
}

export const api = {
  health: () => request<Health>("/health"),
  chat,
  /** Only the request id, the vote and a reason code travel: never text. */
  feedback: (requestId: string, vote: FeedbackVote, reason?: FeedbackReason) =>
    request<FeedbackResponse>("/feedback", json({ request_id: requestId, vote, ...(reason ? { reason } : {}) })),
  triage: (text: string) => request<TriageResponse>("/triage", json({ text })),
  drift: () => request<DriftSummary>("/demo/drift/summary"),
  quality: () => request<QualityResponse>("/demo/quality"),
  classifier: () => request<ClassifierResponse>("/demo/classifier"),
  /** Same bearer token as /metrics. Without a token no header is sent (the API allows that only in development). */
  reviewFailures: (token?: string) =>
    request<FailureQueue>("/review/failures", token ? { headers: { Authorization: `Bearer ${token}` } } : undefined),
};

/** Human message of an error body ("Value error, " prefix of Pydantic removed). */
export function errorMessage(body: ErrorBody): string {
  if (typeof body.detail === "string") return body.detail;
  if (Array.isArray(body.detail)) {
    return body.detail.map((item) => String(item.msg ?? "").replace(/^Value error, /, "")).join(" ");
  }
  return "Erro inesperado.";
}
