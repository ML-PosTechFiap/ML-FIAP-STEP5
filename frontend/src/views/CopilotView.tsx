import { ArrowUp, Ban, PanelRightClose, PanelRightOpen, Route, ShieldAlert, Wrench, type LucideIcon } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { AssistantMessage, Thinking, type Reply } from "../components/AssistantMessage";
import { Inspector } from "../components/Inspector";
import { Breadcrumb } from "../components/ui";
import { api } from "../lib/api";
import { EXAMPLES, KIND_LABEL, MAX_CHARS, type ExampleKind } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";
import { buildHistory, type Turn } from "../lib/history";
import { chatSteps, idleSteps, runningSteps } from "../lib/pipeline";

type Message = { id: number; role: "user"; text: string } | { id: number; role: "assistant"; reply: Reply | null; question: string };

const KIND_ICON: Record<ExampleKind, LucideIcon> = { rag: Wrench, guard: ShieldAlert, route: Route, validation: Ban };

let nextId = 1;

/** Question/reply pairs of the thread, in order (the user message is followed by its assistant message). */
function turnsOf(messages: Message[]): Turn[] {
  return messages.flatMap((message) => (message.role === "assistant" ? [{ question: message.question, reply: message.reply }] : []));
}

function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[78%] rounded-xl bg-accent-soft px-4 py-2.5 text-[15px] leading-6 text-ink">
        <p className="line-clamp-6 break-words whitespace-pre-wrap">{text.trim() ? text : <span className="text-ink-2">(só espaços)</span>}</p>
        {text.length > 300 && <p className="mt-1 text-xs text-ink-2">{text.length} caracteres</p>}
      </div>
    </div>
  );
}

function Composer({ value, onChange, onSend, busy }: { value: string; onChange: (value: string) => void; onSend: () => void; busy: boolean }) {
  const area = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const node = area.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(node.scrollHeight, 200)}px`;
  }, [value]);
  useEffect(() => {
    if (!busy) area.current?.focus();
  }, [busy]);
  const length = value.trim().length;
  return (
    <form
      className="rounded-xl border border-line-strong bg-surface shadow-card transition focus-within:border-accent focus-within:shadow-pop"
      onSubmit={(event) => {
        event.preventDefault();
        onSend();
      }}
    >
      <label htmlFor="question" className="sr-only">
        Chamado ou pergunta
      </label>
      <textarea
        id="question"
        ref={area}
        rows={1}
        value={value}
        maxLength={1200}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            onSend();
          }
        }}
        placeholder="Descreva o problema com o roteador (em inglês, como o manual)"
        className="block w-full resize-none bg-transparent px-4 pt-3.5 pb-1 text-sm leading-6 text-ink outline-none placeholder:text-ink-3"
      />
      <div className="flex items-center justify-between gap-3 px-3 pb-2.5">
        <span className={`pl-1 text-xs tabular-nums ${length > MAX_CHARS ? "font-medium text-bad" : "text-ink-3"}`}>
          {length}/{MAX_CHARS} · Enter envia, Shift+Enter quebra a linha
        </span>
        <button
          type="submit"
          disabled={busy}
          aria-label="Enviar"
          className="grid size-8 place-items-center rounded-full bg-accent text-on-accent transition hover:bg-accent-strong disabled:bg-line disabled:text-ink-3"
        >
          <ArrowUp className="size-4" aria-hidden />
        </button>
      </div>
    </form>
  );
}

function EmptyState({ composer, onPick }: { composer: ReactNode; onPick: (text: string) => void }) {
  const root = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      gsap.from(".fade-in", { opacity: 0, y: 6, duration: d(0.35), stagger: d(0.05), ease: "power1.out" });
    },
    { scope: root },
  );
  const kinds = Object.keys(KIND_LABEL) as ExampleKind[];
  return (
    <div ref={root} className="flex-1 overflow-y-auto px-4">
      <div className="mx-auto w-full max-w-3xl pt-[10vh] pb-10">
        <h1 className="fade-in text-center text-[28px] leading-9 font-semibold tracking-tight md:text-[35px] md:leading-[44px]">Como posso ajudar?</h1>
        <p className="fade-in mx-auto mt-2 max-w-xl text-center text-[15px] leading-6 text-ink-2">
          Pergunte sobre o roteador Orbitlink AX3000. As dúvidas técnicas são respondidas só com o manual em PDF, citando a página.
        </p>
        <div className="fade-in mt-8">{composer}</div>
        <div className="mt-10 grid gap-6 sm:grid-cols-2">
          {kinds.map((kind) => {
            const Icon = KIND_ICON[kind];
            return (
              <div key={kind} className="fade-in">
                <div className="mb-2 flex items-center gap-1.5 px-1 text-xs font-medium text-ink-3">
                  <Icon className="size-3.5" aria-hidden />
                  {KIND_LABEL[kind]}
                </div>
                <div className="divide-y divide-line overflow-hidden rounded-xl border border-line bg-surface">
                  {EXAMPLES.filter((example) => example.kind === kind).map((example) => (
                    <button
                      key={example.label}
                      type="button"
                      onClick={() => onPick(example.text)}
                      title={example.text.trim() ? example.text.slice(0, 160) : "(só espaços)"}
                      className="flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left text-sm transition hover:bg-canvas"
                    >
                      <span className="text-ink">{example.label}</span>
                      <span className="text-right text-xs text-ink-3">{example.hint}</span>
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

export function CopilotView() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [fresh, setFresh] = useState<number | null>(null);
  // Open beside the chat on wide screens; on smaller ones it is a drawer, closed until asked for.
  const [showSteps, setShowSteps] = useState(() => window.matchMedia("(min-width: 1280px)").matches);
  const closeSteps = useCallback(() => setShowSteps(false), []);
  useEffect(() => {
    // Crossing the breakpoint resets the panel: open on desktop, closed drawer on smaller screens.
    const wide = window.matchMedia("(min-width: 1280px)");
    const sync = (event: MediaQueryListEvent) => setShowSteps(event.matches);
    wide.addEventListener("change", sync);
    return () => wide.removeEventListener("change", sync);
  }, []);
  const thread = useRef<HTMLDivElement>(null);

  const selectedReply = useMemo(() => {
    const message = messages.find((item) => item.id === selected);
    return message && message.role === "assistant" ? message : null;
  }, [messages, selected]);

  const steps = !selectedReply ? idleSteps() : selectedReply.reply ? chatSteps(selectedReply.reply.code, selectedReply.reply.body) : runningSteps();
  const runKey = selectedReply ? `${selectedReply.id}-${selectedReply.reply ? "done" : "run"}` : "idle";

  useEffect(() => {
    thread.current?.scrollTo({ top: thread.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  async function send(question: string) {
    if (busy) return;
    const userId = nextId++;
    const replyId = nextId++;
    // Earlier answered exchanges travel with the question (at most 3), so a follow-up like "and the 5 GHz one?" works.
    const history = buildHistory(turnsOf(messages));
    setMessages((list) => [...list, { id: userId, role: "user", text: question }, { id: replyId, role: "assistant", reply: null, question }]);
    setSelected(replyId);
    setText("");
    setBusy(true);
    let reply: Reply;
    try {
      reply = await api.chat(question, history);
    } catch {
      reply = { code: 0, body: { detail: "Não foi possível falar com a API. Ela está rodando?" }, ms: 0 };
    }
    setFresh(replyId);
    setMessages((list) => list.map((item) => (item.id === replyId ? { ...item, reply } : item)));
    setBusy(false);
  }

  const composer = <Composer value={text} onChange={setText} onSend={() => send(text)} busy={busy} />;

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line bg-surface px-4 py-3 md:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <Breadcrumb page="Copilot" />
            <span className="hidden truncate text-sm text-ink-3 lg:inline">Manual do roteador Orbitlink AX3000</span>
          </div>
          <button
            type="button"
            onClick={() => setShowSteps((value) => !value)}
            aria-pressed={showSteps}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-sm text-ink transition hover:bg-canvas"
          >
            {showSteps ? <PanelRightClose className="size-4" aria-hidden /> : <PanelRightOpen className="size-4" aria-hidden />}
            Etapas
          </button>
        </div>

        {messages.length === 0 ? (
          <EmptyState composer={composer} onPick={send} />
        ) : (
          <>
            <div ref={thread} className="flex-1 overflow-y-auto" aria-live="polite">
              <div className="mx-auto max-w-3xl space-y-8 px-4 py-8">
                {messages.map((message) =>
                  message.role === "user" ? (
                    <UserMessage key={message.id} text={message.text} />
                  ) : message.reply ? (
                    <AssistantMessage
                      key={message.id}
                      reply={message.reply}
                      question={message.question}
                      selected={message.id === selected}
                      animate={message.id === fresh}
                      onSelect={() => {
                        setSelected(message.id);
                        setShowSteps(true);
                      }}
                    />
                  ) : (
                    <Thinking key={message.id} />
                  ),
                )}
              </div>
            </div>
            <div className="mx-auto w-full max-w-3xl px-4 pb-4">
              <div className="mb-2 flex gap-1.5 overflow-x-auto pb-1">
                {EXAMPLES.map((example) => (
                  <button
                    key={example.label}
                    type="button"
                    disabled={busy}
                    onClick={() => send(example.text)}
                    className="shrink-0 rounded-full border border-line bg-surface px-3 py-1 text-xs text-ink-2 transition hover:border-accent hover:bg-accent-soft hover:text-accent disabled:opacity-50"
                  >
                    {example.label}
                  </button>
                ))}
              </div>
              {composer}
              <p className="mt-2 text-center text-xs text-ink-3">As respostas vêm só do manual em PDF do roteador fictício Orbitlink AX3000.</p>
            </div>
          </>
        )}
      </div>
      {showSteps && <Inspector steps={steps} runKey={runKey} onClose={closeSteps} />}
    </div>
  );
}
