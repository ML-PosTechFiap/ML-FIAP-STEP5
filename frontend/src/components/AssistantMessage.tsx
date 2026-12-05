import { Braces, ChevronDown, FileText, Gauge, GitBranch, Lock, ShieldAlert, Sparkles, Tags, Timer } from "lucide-react";
import { useRef, useState, type ReactNode } from "react";

import { errorMessage, type ChatResponse, type ErrorBody } from "../lib/api";
import { REASON_LABEL, ROUTING_LABEL, STATUS_LABEL, dec, pct, piiList, type Tone } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";
import { Answer } from "./Answer";
import { Badge, Bar, Chip } from "./ui";

export type Reply = { code: number; body: ChatResponse | ErrorBody; ms: number };

const ERROR_TITLE: Record<number, string> = {
  422: "Entrada recusada pela validação",
  429: "Muitas requisições em 1 minuto",
  503: "LLM ou RAG indisponível",
};

function Avatar() {
  return (
    <div className="relative grid size-9 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-brand-400 via-brand-500 to-brand-600 shadow-lg shadow-brand-500/30">
      <Sparkles className="size-4 text-white" aria-hidden />
    </div>
  );
}

export function Thinking() {
  return (
    <div className="flex gap-3">
      <Avatar />
      <div className="glass flex items-center gap-3 rounded-2xl rounded-tl-md px-4 py-3 text-sm text-ink-300">
        <span className="flex gap-1" aria-hidden>
          <span className="thinking-dot size-1.5 rounded-full bg-brand-400" />
          <span className="thinking-dot size-1.5 rounded-full bg-brand-500" />
          <span className="thinking-dot size-1.5 rounded-full bg-brand-600" />
        </span>
        Validando, mascarando dados, classificando e buscando no manual…
      </div>
    </div>
  );
}

function Fact({ icon, label, children }: { icon: ReactNode; label: string; children: ReactNode }) {
  return (
    <div className="rounded-xl bg-ink-900/70 px-3 py-2.5 ring-1 ring-inset ring-white/6">
      <div className="flex items-center gap-1.5 text-[11px] font-medium tracking-wider text-ink-400 uppercase">
        {icon}
        {label}
      </div>
      <div className="mt-1 text-sm text-ink-100">{children}</div>
    </div>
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
  const root = useRef<HTMLDivElement>(null);
  const [showJson, setShowJson] = useState(false);
  const [page, setPage] = useState<number | null>(null);
  const isChat = "guardrails" in reply.body;
  const body = isChat ? (reply.body as ChatResponse) : null;

  useGSAP(
    () => {
      if (!animate) return;
      gsap.from(".reveal", { opacity: 0, y: 10, duration: d(0.5), stagger: d(0.08), delay: d(0.5), ease: "power2.out" });
    },
    { scope: root, dependencies: [animate] },
  );

  const status = body ? STATUS_LABEL[body.status] : { label: ERROR_TITLE[reply.code] ?? `Erro ${reply.code}`, tone: "bad" as Tone };
  const answerText = body ? body.answer : errorMessage(reply.body as ErrorBody);

  const cite = (target: number) => {
    setPage(target);
    const card = root.current?.querySelector<HTMLElement>(`[data-page="${target}"]`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      gsap.fromTo(card, { boxShadow: "0 0 0 2px rgba(99,102,241,.9)" }, { boxShadow: "0 0 0 0px rgba(99,102,241,0)", duration: d(1.6) });
    }
  };

  return (
    <div ref={root} className="flex gap-3">
      <Avatar />
      <div
        onClick={onSelect}
        className={`min-w-0 flex-1 cursor-pointer rounded-2xl rounded-tl-md p-4 transition ${
          selected ? "ring-gradient" : "glass hover:bg-ink-800/80"
        }`}
      >
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={status.tone}>{status.label}</Badge>
          <Chip>HTTP {reply.code}</Chip>
          <Chip>
            <Timer className="size-3" aria-hidden />
            {reply.ms} ms
          </Chip>
          <button
            type="button"
            onClick={(event) => {
              event.stopPropagation();
              onSelect();
            }}
            aria-pressed={selected}
            className="ml-auto rounded-md px-2 py-0.5 text-xs text-ink-400 ring-1 ring-inset ring-white/10 transition hover:text-ink-100 focus-visible:ring-brand-500"
          >
            {selected ? "Etapas ao lado" : "Ver etapas"}
          </button>
          {body?.guardrails.reason && (
            <Chip className="text-warn">
              <ShieldAlert className="size-3" aria-hidden />
              {REASON_LABEL[body.guardrails.reason] ?? body.guardrails.reason}
            </Chip>
          )}
        </div>

        <div className="mt-3">
          <Answer text={answerText} animate={animate} onCite={cite} />
          {reply.code === 422 && <p className="mt-2 text-xs text-ink-400">O erro 422 não devolve o texto enviado (LGPD).</p>}
        </div>

        {body && (body.category || body.routing || body.guardrails.pii_masked.length > 0) && (
          <div className="reveal mt-4 grid grid-cols-2 gap-2 lg:grid-cols-4">
            {body.category && (
              <Fact icon={<Tags className="size-3" />} label="Fila prevista">
                <span className="block truncate" title={body.category}>
                  {body.category}
                </span>
              </Fact>
            )}
            {body.confidence != null && (
              <Fact icon={<Gauge className="size-3" />} label="Confiança">
                {pct(body.confidence)}
                <Bar value={body.confidence} className="mt-1.5" />
              </Fact>
            )}
            {body.routing && (
              <Fact icon={<GitBranch className="size-3" />} label="Roteamento">
                {ROUTING_LABEL[body.routing.reason]}
              </Fact>
            )}
            <Fact icon={<Lock className="size-3" />} label="Dados pessoais">
              {body.guardrails.pii_masked.length ? (
                <span className="text-warn">Mascarados: {piiList(body.guardrails.pii_masked)}</span>
              ) : (
                <span className="text-ink-300">Nenhum encontrado</span>
              )}
            </Fact>
          </div>
        )}

        {body && body.sources.length > 0 && (
          <div className="reveal mt-4">
            <div className="mb-2 flex items-center gap-1.5 text-[11px] font-medium tracking-wider text-ink-400 uppercase">
              <FileText className="size-3" aria-hidden /> Fontes no manual
            </div>
            <div className="grid gap-2 md:grid-cols-2">
              {body.sources.map((source) => (
                <article
                  key={`${source.page}-${source.score}`}
                  data-page={source.page}
                  className={`rounded-xl bg-ink-900/70 p-3 ring-1 ring-inset transition ${page === source.page ? "ring-brand-500/60" : "ring-white/6"}`}
                >
                  <header className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-brand-400">Página {source.page}</span>
                    <span className="text-ink-400">similaridade {dec(source.score)}</span>
                  </header>
                  <Bar value={source.score} className="my-2" />
                  <p className="line-clamp-4 text-xs leading-5 text-ink-300">{source.excerpt}</p>
                  <p className="mt-1 truncate text-[11px] text-ink-600">{source.source}</p>
                </article>
              ))}
            </div>
          </div>
        )}

        <div className="reveal mt-3">
          <button
            type="button"
            onClick={(event) => {
              event.stopPropagation();
              setShowJson((value) => !value);
            }}
            className="inline-flex items-center gap-1.5 text-xs text-ink-400 transition hover:text-ink-100"
          >
            <Braces className="size-3.5" aria-hidden />
            {showJson ? "Esconder" : "Ver"} JSON da API
            <ChevronDown className={`size-3.5 transition ${showJson ? "rotate-180" : ""}`} aria-hidden />
          </button>
          {showJson && (
            <pre className="mt-2 max-h-80 overflow-auto rounded-xl bg-ink-950/80 p-3 font-mono text-[11px] leading-5 text-ink-300 ring-1 ring-inset ring-white/6">
              {JSON.stringify(reply.body, null, 2)}
            </pre>
          )}
        </div>
      </div>
    </div>
  );
}
