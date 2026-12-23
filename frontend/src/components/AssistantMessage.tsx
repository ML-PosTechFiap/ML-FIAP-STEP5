import { Braces, FileText, LifeBuoy, ListChecks, ThumbsDown, ThumbsUp } from "lucide-react";
import { useState, type ReactNode } from "react";

import { api, errorMessage, type ChatResponse, type ErrorBody, type FeedbackReason, type FeedbackResponse, type FeedbackVote } from "../lib/api";
import { interpretedAs } from "../lib/history";
import { REASON_LABEL, ROUTING_LABEL, STATUS_LABEL, dec, pct, piiList, type Tone } from "../lib/labels";
import { Answer } from "./Answer";
import { Badge } from "./ui";

export type Reply = { code: number; body: ChatResponse | ErrorBody; ms: number; requestId?: string };

const ERROR_TITLE: Record<number, string> = {
  422: "Entrada recusada pela validação",
  429: "Muitas requisições em 1 minuto",
  503: "LLM ou RAG indisponível",
};

function Avatar() {
  return (
    <div className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-md bg-accent text-on-accent">
      <LifeBuoy className="size-3.5" aria-hidden />
    </div>
  );
}

export function Thinking() {
  return (
    <div className="flex gap-4">
      <Avatar />
      <div className="flex items-center gap-2 pt-1 text-sm text-ink-3">
        Analisando o chamado
        <span className="flex gap-1" aria-hidden>
          <span className="thinking-dot size-1 rounded-full bg-ink-3" />
          <span className="thinking-dot size-1 rounded-full bg-ink-3" />
          <span className="thinking-dot size-1 rounded-full bg-ink-3" />
        </span>
      </div>
    </div>
  );
}

function Action({ icon, children, active, onClick }: { icon: ReactNode; children: ReactNode; active?: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs transition ${
        active ? "bg-accent-soft text-accent" : "text-ink-2 hover:bg-line/60 hover:text-ink"
      }`}
    >
      {icon}
      {children}
    </button>
  );
}

const REASONS: { id: FeedbackReason; label: string }[] = [
  { id: "incorrect", label: "Incorreta" },
  { id: "incomplete", label: "Incompleta" },
  { id: "not_in_manual", label: "Não está no manual" },
  { id: "off_topic", label: "Fora do assunto" },
  { id: "other", label: "Outro motivo" },
];

type FeedbackState = "idle" | "choosing" | "sending" | "sent" | "ignored" | "failed";

/** 👍/👎 on one answer. Only the request id, the vote and a reason code are sent (never text). One vote per answer. */
function Feedback({ requestId }: { requestId: string }) {
  const [state, setState] = useState<FeedbackState>("idle");
  const [vote, setVote] = useState<FeedbackVote | null>(null);

  async function send(next: FeedbackVote, reason?: FeedbackReason) {
    setVote(next);
    setState("sending");
    try {
      const result = await api.feedback(requestId, next, reason);
      const status = result.code === 200 ? (result.body as FeedbackResponse).status : null;
      setState(status === null ? "failed" : status === "ignored" ? "ignored" : "sent");
    } catch {
      setState("failed");
    }
    // The reason chips unmount after a choice: hand focus to the question box instead of letting it fall to <body>.
    document.getElementById("question")?.focus();
  }

  const locked = state === "sending" || state === "sent" || state === "ignored";
  const thumb = (kind: FeedbackVote, label: string, Icon: typeof ThumbsUp) => (
    <button
      type="button"
      disabled={locked}
      aria-label={label}
      aria-pressed={vote === kind && state !== "idle"}
      onClick={() => {
        if (kind === "up") {
          void send("up");
        } else {
          setVote("down");
          setState("choosing");
        }
      }}
      className={`grid size-7 place-items-center rounded-md transition disabled:cursor-default ${
        vote === kind && state !== "idle" ? "bg-accent-soft text-accent" : "text-ink-2 hover:bg-line/60 hover:text-ink disabled:opacity-50"
      }`}
    >
      <Icon className="size-3.5" aria-hidden />
    </button>
  );

  return (
    <div className="mt-1 -ml-2 flex flex-wrap items-center gap-1" role="group" aria-label="Avaliar a resposta">
      {thumb("up", "Resposta útil", ThumbsUp)}
      {thumb("down", "Resposta não ajudou", ThumbsDown)}
      <span role="status" className="ml-1 text-xs text-ink-3">
        {state === "sent" && "Obrigado pelo voto."}
        {state === "ignored" && "Não consegui associar o voto a esta resposta."}
        {state === "sending" && "Enviando…"}
        {state === "failed" && "Não foi possível enviar o voto. Tente de novo."}
      </span>
      {state === "choosing" && (
        <div className="flex basis-full flex-wrap items-center gap-1 pt-1 pl-2" role="group" aria-label="Motivo (opcional)">
          <span className="text-xs text-ink-3">O que faltou?</span>
          {REASONS.map((reason) => (
            <button
              key={reason.id}
              type="button"
              onClick={() => void send("down", reason.id)}
              className="rounded-full border border-line px-2.5 py-0.5 text-xs text-ink-2 transition hover:border-accent hover:text-accent"
            >
              {reason.label}
            </button>
          ))}
          <button type="button" onClick={() => void send("down")} className="px-2 py-0.5 text-xs text-ink-3 underline hover:text-ink">
            Enviar sem motivo
          </button>
        </div>
      )}
    </div>
  );
}

export function AssistantMessage({
  reply,
  question,
  selected,
  animate,
  onSelect,
}: {
  reply: Reply;
  question: string;
  selected: boolean;
  animate: boolean;
  onSelect: () => void;
}) {
  const [showSources, setShowSources] = useState(false);
  const [showJson, setShowJson] = useState(false);
  const [page, setPage] = useState<number | null>(null);
  const body = "guardrails" in reply.body ? (reply.body as ChatResponse) : null;

  const status = body ? STATUS_LABEL[body.status] : { label: ERROR_TITLE[reply.code] ?? `Erro ${reply.code}`, tone: "bad" as Tone };
  const answerText = body ? body.answer : errorMessage(reply.body as ErrorBody);

  const interpreted = body ? interpretedAs(question, body) : null;

  const cite = (target: number) => {
    setShowSources(true);
    setPage(target);
  };

  const facts: ReactNode[] = [];
  if (body?.category) facts.push(<span key="cat">Fila: {body.category} ({pct(body.confidence)})</span>);
  if (body?.routing) facts.push(<span key="route">Roteamento: {ROUTING_LABEL[body.routing.reason].toLowerCase()}</span>);
  if (body?.guardrails.pii_masked.length) {
    facts.push(
      <span key="pii" className="text-warn">
        Dados mascarados: {piiList(body.guardrails.pii_masked)}
      </span>,
    );
  }
  facts.push(
    <span key="http">
      HTTP {reply.code} · {reply.ms} ms
    </span>,
  );

  return (
    <div className="flex gap-4">
      <Avatar />
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="font-semibold">Copilot</span>
          <Badge tone={status.tone}>{status.label}</Badge>
          {body?.guardrails.reason && <span className="text-xs text-ink-3">{REASON_LABEL[body.guardrails.reason] ?? body.guardrails.reason}</span>}
        </div>

        <div className="mt-1.5">
          {body ? (
            <Answer text={answerText} animate={animate} onCite={cite} />
          ) : (
            <div className="rounded-lg border border-bad/20 bg-bad-soft px-3.5 py-2.5 text-sm text-bad">
              {answerText}
              {reply.code === 422 && <div className="mt-1 text-xs text-ink-2">O erro 422 não devolve o texto enviado (LGPD).</div>}
            </div>
          )}
        </div>

        {body && interpreted && (
          <p className="mt-1.5 text-xs text-ink-3">
            interpretado como: <span className="text-ink-2">{interpreted}</span>
          </p>
        )}

        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-ink-3">{facts}</div>

        <div className="mt-2 -ml-2 flex flex-wrap gap-1">
          {body && body.sources.length > 0 && (
            <Action icon={<FileText className="size-3.5" aria-hidden />} active={showSources} onClick={() => setShowSources((value) => !value)}>
              Fontes ({body.sources.length})
            </Action>
          )}
          <Action icon={<ListChecks className="size-3.5" aria-hidden />} active={selected} onClick={onSelect}>
            Etapas
          </Action>
          <Action icon={<Braces className="size-3.5" aria-hidden />} active={showJson} onClick={() => setShowJson((value) => !value)}>
            JSON
          </Action>
        </div>

        {body && reply.requestId && <Feedback requestId={reply.requestId} />}

        {showSources && body && (
          <ul className="mt-2 divide-y divide-line overflow-hidden rounded-lg border border-line bg-surface">
            {body.sources.map((source) => (
              <li key={`${source.page}-${source.score}`} className={`px-3.5 py-3 ${page === source.page ? "bg-accent-soft/60" : ""}`}>
                <div className="flex items-center justify-between gap-3 text-xs">
                  <span className="font-medium text-ink">
                    Página {source.page} · <span className="font-normal text-ink-3">{source.source}</span>
                  </span>
                  <span className="text-ink-3">similaridade {dec(source.score)}</span>
                </div>
                <p className="mt-1 line-clamp-3 text-sm leading-6 text-ink-2">{source.excerpt}</p>
              </li>
            ))}
          </ul>
        )}

        {showJson && (
          <pre className="mt-2 max-h-80 overflow-auto rounded-lg border border-line bg-canvas p-3 font-mono text-xs leading-5 text-ink-2">
            {JSON.stringify(reply.body, null, 2)}
          </pre>
        )}
      </div>
    </div>
  );
}
