import { Braces, FileText, LifeBuoy, ListChecks } from "lucide-react";
import { useState, type ReactNode } from "react";

import { errorMessage, type ChatResponse, type ErrorBody } from "../lib/api";
import { REASON_LABEL, ROUTING_LABEL, STATUS_LABEL, dec, pct, piiList, type Tone } from "../lib/labels";
import { Answer } from "./Answer";
import { Badge } from "./ui";

export type Reply = { code: number; body: ChatResponse | ErrorBody; ms: number };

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

export function AssistantMessage({
  reply,
  selected,
  animate,
  onSelect,
}: {
  reply: Reply;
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
