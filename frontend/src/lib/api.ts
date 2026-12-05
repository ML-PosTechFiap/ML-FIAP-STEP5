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

export interface ApiResult<T> {
  code: number;
  body: T | ErrorBody;
  ms: number;
}

export function isError<T>(result: ApiResult<T>): result is ApiResult<T> & { body: ErrorBody } {
  return result.code !== 200 && !(result.code === 400 && "guardrails" in (result.body as object));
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
  return { code: response.status, body, ms: Math.round(performance.now() - started) };
}

const json = (payload: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});

export const api = {
  health: () => request<Health>("/health"),
  chat: (question: string) => request<ChatResponse>("/chat", json({ question })),
  triage: (text: string) => request<TriageResponse>("/triage", json({ text })),
  drift: () => request<DriftSummary>("/demo/drift/summary"),
};

/** Human message of an error body ("Value error, " prefix of Pydantic removed). */
export function errorMessage(body: ErrorBody): string {
  if (typeof body.detail === "string") return body.detail;
  if (Array.isArray(body.detail)) {
    return body.detail.map((item) => String(item.msg ?? "").replace(/^Value error, /, "")).join(" ");
  }
  return "Erro inesperado.";
}
