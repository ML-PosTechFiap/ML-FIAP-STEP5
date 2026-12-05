import { ArrowUp, Ban, MessageSquareText, Route, ShieldAlert, Trash2, User, Wrench, type LucideIcon } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { AssistantMessage, Thinking, type Reply } from "../components/AssistantMessage";
import { PipelinePanel } from "../components/PipelinePanel";
import { api } from "../lib/api";
import { EXAMPLES, KIND_LABEL, MAX_CHARS, type ExampleKind } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";
import { chatSteps, idleSteps, runningSteps } from "../lib/pipeline";

type Message = { id: number; role: "user"; text: string } | { id: number; role: "assistant"; reply: Reply | null };

const KIND_ICON: Record<ExampleKind, LucideIcon> = { rag: Wrench, guard: ShieldAlert, route: Route, validation: Ban };

let nextId = 1;

function UserBubble({ text }: { text: string }) {
  const shown = text.trim() ? text : "(só espaços)";
  return (
    <div className="flex justify-end gap-3">
      <div className="max-w-[80%] rounded-2xl rounded-tr-md bg-gradient-to-br from-brand-500/25 to-brand-600/20 px-4 py-2.5 text-[15px] leading-6 text-ink-100 ring-1 ring-inset ring-brand-500/25">
        <p className="line-clamp-5 break-words whitespace-pre-wrap">{shown}</p>
        {text.length > 300 && <p className="mt-1 text-[11px] text-ink-400">{text.length} caracteres</p>}
      </div>
      <div className="grid size-9 shrink-0 place-items-center rounded-xl bg-ink-700 ring-1 ring-white/10">
        <User className="size-4 text-ink-300" aria-hidden />
      </div>
    </div>
  );
}

function Welcome({ onPick }: { onPick: (text: string) => void }) {
  const root = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      const tl = gsap.timeline();
      tl.from(".hero > *", { opacity: 0, y: 16, duration: d(0.7), stagger: d(0.1), ease: "power3.out" });
      tl.from(".example", { opacity: 0, y: 14, scale: 0.98, duration: d(0.45), stagger: d(0.04), ease: "power2.out" }, "-=0.35");
    },
    { scope: root },
  );
  const kinds = Object.keys(KIND_LABEL) as ExampleKind[];
  return (
    <div ref={root} className="mx-auto flex max-w-3xl flex-col items-center py-8 text-center">
      <div className="hero flex flex-col items-center">
        <span className="mb-4 inline-flex items-center gap-2 rounded-full bg-white/5 px-3 py-1 text-xs text-ink-300 ring-1 ring-white/10">
          <span className="size-1.5 rounded-full bg-ok shadow-[0_0_8px] shadow-ok" /> Manual do roteador Orbitlink AX3000 indexado
        </span>
        <h1 className="text-4xl font-semibold tracking-tight md:text-5xl">
          Como posso <span className="text-gradient">ajudar</span> hoje?
        </h1>
        <p className="mt-3 max-w-xl text-ink-300">
          Descreva o problema. O chamado passa por validação, guardrails e triagem, e as dúvidas técnicas são respondidas só com
          o manual em PDF, citando a página.
        </p>
      </div>
      <div className="mt-8 grid w-full gap-3 text-left sm:grid-cols-2">
        {kinds.map((kind) => {
          const Icon = KIND_ICON[kind];
          return (
            <div key={kind} className="example glass rounded-2xl p-3">
              <div className="mb-2 flex items-center gap-2 px-1 text-xs font-medium text-ink-300">
                <Icon className="size-3.5 text-brand-400" aria-hidden />
                {KIND_LABEL[kind]}
              </div>
              <div className="grid gap-1.5">
                {EXAMPLES.filter((example) => example.kind === kind).map((example) => (
                  <button
                    key={example.label}
                    type="button"
                    onClick={() => onPick(example.text)}
                    title={example.text.trim() ? example.text.slice(0, 160) : "(só espaços)"}
                    className="group flex items-center justify-between gap-3 rounded-xl px-3 py-2 text-left text-sm text-ink-100 transition hover:bg-white/6"
                  >
                    <span>{example.label}</span>
                    <span className="text-[11px] text-ink-400 transition group-hover:text-brand-400">{example.hint}</span>
                  </button>
                ))}
              </div>
            </div>
          );
        })}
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
  const thread = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);

  const selectedReply = useMemo(() => {
    const message = messages.find((item) => item.id === selected);
    return message && message.role === "assistant" ? message : null;
  }, [messages, selected]);

  const steps = !selectedReply ? idleSteps() : selectedReply.reply ? chatSteps(selectedReply.reply.code, selectedReply.reply.body) : runningSteps();
  const runKey = selectedReply ? `${selectedReply.id}-${selectedReply.reply ? "done" : "run"}` : "idle";

  useEffect(() => {
    thread.current?.scrollTo({ top: thread.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    const area = input.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, 180)}px`;
  }, [text]);

  async function send(question: string) {
    if (busy) return;
    const userId = nextId++;
    const replyId = nextId++;
    setMessages((list) => [...list, { id: userId, role: "user", text: question }, { id: replyId, role: "assistant", reply: null }]);
    setSelected(replyId);
    setText("");
    setBusy(true);
    let reply: Reply;
    try {
      reply = await api.chat(question);
    } catch {
      reply = { code: 0, body: { detail: "Não foi possível falar com a API. Ela está rodando?" }, ms: 0 };
    }
    setFresh(replyId);
    setMessages((list) => list.map((item) => (item.id === replyId ? { ...item, reply } : item)));
    setBusy(false);
    input.current?.focus();
  }

  const length = text.trim().length;

  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_340px]">
      <div className="glass flex h-[calc(100vh-150px)] min-h-[560px] flex-col overflow-hidden rounded-2xl">
        <div ref={thread} className="flex-1 space-y-5 overflow-y-auto px-4 py-5 md:px-6" aria-live="polite">
          {messages.length === 0 ? (
            <Welcome onPick={send} />
          ) : (
            messages.map((message) =>
              message.role === "user" ? (
                <UserBubble key={message.id} text={message.text} />
              ) : message.reply ? (
                <AssistantMessage
                  key={message.id}
                  reply={message.reply}
                  selected={message.id === selected}
                  animate={message.id === fresh}
                  onSelect={() => setSelected(message.id)}
                />
              ) : (
                <Thinking key={message.id} />
              ),
            )
          )}
        </div>

        <div className="border-t border-white/6 bg-ink-900/60 p-3 md:p-4">
          {messages.length > 0 && (
            <div className="mb-2 flex gap-1.5 overflow-x-auto pb-1">
              {EXAMPLES.map((example) => (
                <button
                  key={example.label}
                  type="button"
                  disabled={busy}
                  onClick={() => send(example.text)}
                  className="shrink-0 rounded-full bg-white/5 px-3 py-1 text-xs text-ink-300 ring-1 ring-inset ring-white/10 transition hover:text-ink-100 hover:ring-brand-500/40 disabled:opacity-40"
                >
                  {example.label}
                </button>
              ))}
            </div>
          )}
          <form
            className="ring-gradient flex items-end gap-2 rounded-2xl p-2"
            onSubmit={(event) => {
              event.preventDefault();
              send(text);
            }}
          >
            <MessageSquareText className="mb-2.5 ml-2 size-5 shrink-0 text-ink-400" aria-hidden />
            <label htmlFor="question" className="sr-only">
              Chamado ou pergunta
            </label>
            <textarea
              id="question"
              ref={input}
              rows={1}
              value={text}
              maxLength={1200}
              onChange={(event) => setText(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  send(text);
                }
              }}
              placeholder="Pergunte sobre o roteador (em inglês, como o manual)…"
              className="max-h-44 flex-1 resize-none bg-transparent py-2 text-[15px] text-ink-100 placeholder:text-ink-400 focus:outline-none"
            />
            <span className={`mb-2.5 text-xs tabular-nums ${length > MAX_CHARS ? "font-semibold text-bad" : "text-ink-400"}`}>
              {length}/{MAX_CHARS}
            </span>
            <button
              type="submit"
              disabled={busy}
              aria-label="Enviar"
              className="grid size-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-brand-400 via-brand-500 to-brand-600 text-white shadow-lg shadow-brand-500/30 transition hover:brightness-110 disabled:opacity-50"
            >
              <ArrowUp className="size-5" aria-hidden />
            </button>
          </form>
          <div className="mt-2 flex items-center justify-between px-1 text-[11px] text-ink-400">
            <span>Enter envia · Shift+Enter quebra a linha · o envio vazio mostra a validação</span>
            {messages.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setMessages([]);
                  setSelected(null);
                }}
                className="inline-flex items-center gap-1 transition hover:text-ink-100"
              >
                <Trash2 className="size-3" aria-hidden /> Limpar conversa
              </button>
            )}
          </div>
        </div>
      </div>

      <aside className="lg:sticky lg:top-24 lg:self-start">
        <PipelinePanel steps={steps} runKey={runKey} />
      </aside>
    </div>
  );
}
