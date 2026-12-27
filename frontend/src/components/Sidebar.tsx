import { Activity, BookOpen, ClipboardCheck, ExternalLink, ListChecks, Layers, LifeBuoy, MessageSquare, Search, SquarePen, Tags, type LucideIcon } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";

import type { Health } from "../lib/api";
import { pickFocusTarget } from "../lib/focus";

export type Tab = "copilot" | "triage" | "drift" | "quality" | "review" | "project";

export const TABS: { id: Tab; label: string; icon: LucideIcon }[] = [
  { id: "copilot", label: "Copilot", icon: MessageSquare },
  { id: "triage", label: "Triagem", icon: Tags },
  { id: "drift", label: "Observabilidade", icon: Activity },
  { id: "quality", label: "Qualidade", icon: ClipboardCheck },
  { id: "review", label: "Revisão", icon: ListChecks },
  { id: "project", label: "Projeto", icon: Layers },
];

export interface ApiState {
  health: Health | null;
  down: boolean;
}

function Status({ state, children }: { state: StatusState; children: string }) {
  const color = { ok: "bg-ok", warn: "bg-warn", bad: "bg-bad", wait: "bg-line-strong" }[state];
  return (
    <div className="flex items-center gap-2 text-ink-2">
      <span className={`size-1.5 shrink-0 rounded-full ${color}`} />
      <span className="truncate">{children}</span>
    </div>
  );
}

type StatusState = "ok" | "warn" | "bad" | "wait";

/** One place for the overall API state, used by the sidebar card and the top bar chip. */
function overall({ health, down }: ApiState): { state: StatusState; label: string } {
  if (down) return { state: "bad", label: "API fora do ar" };
  if (!health) return { state: "wait", label: "Conectando à API…" };
  if (health.model_loaded && health.rag_ready) return { state: "ok", label: "API online" };
  return { state: "warn", label: "API parcial" };
}

const MLFLOW_URL = "http://localhost:5050";

function ApiStatus({ api }: { api: ApiState }) {
  const { health } = api;
  const base = overall(api);
  if (!health) return <Status state={base.state}>{base.label}</Status>;
  return (
    <>
      <Status state={health.model_loaded ? "ok" : "bad"}>
        {health.model_loaded ? `Modelo ${health.model_name} v${health.model_version ?? "?"}` : "Modelo ausente"}
      </Status>
      <Status state={health.rag_ready ? "ok" : "bad"}>{health.rag_ready ? `Manual: ${health.manual_chunks} trechos` : "RAG indisponível"}</Status>
      <Status state={health.llm_configured ? "ok" : "warn"}>{health.llm_configured ? "LLM configurado" : "LLM sem chave"}</Status>
    </>
  );
}

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="grid size-8 place-items-center rounded-full bg-accent text-on-accent shadow-pop">
        <LifeBuoy className="size-4" aria-hidden />
      </div>
      <div className="leading-tight">
        <div className="text-base font-semibold">Support Copilot</div>
        <div className="text-xs text-ink-3">Datathon FIAP · Fase 5</div>
      </div>
    </div>
  );
}

interface NavProps {
  tab: Tab;
  onTab: (tab: Tab) => void;
  onNewChat: () => void;
}

export function Sidebar({ tab, onTab, onNewChat, api }: NavProps & { api: ApiState }) {
  return (
    <aside className="hidden w-64 shrink-0 flex-col border-r border-line bg-sidebar md:flex">
      <div className="px-5 pt-5 pb-4">
        <Brand />
      </div>
      <div className="px-4">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-line-strong bg-surface px-3 py-2 text-sm font-medium text-ink shadow-card transition hover:bg-canvas"
        >
          <SquarePen className="size-[18px] text-accent" aria-hidden />
          Nova conversa
        </button>
      </div>
      <nav className="mt-6 space-y-1 px-4" aria-label="Seções">
        <div className="px-2 pb-2 text-xs font-bold text-ink">Demonstração</div>
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => onTab(id)}
            aria-current={tab === id ? "page" : undefined}
            className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition ${
              tab === id ? "bg-accent font-medium text-on-accent shadow-pop" : "text-ink-2 hover:bg-canvas hover:text-ink"
            }`}
          >
            <Icon className="size-[18px]" aria-hidden />
            {label}
          </button>
        ))}
      </nav>
      <div className="mx-4 mt-auto mb-4 space-y-2 rounded-xl border border-line bg-canvas p-4 text-xs">
        <div className="pb-1 text-xs font-bold text-ink">Estado da API</div>
        <ApiStatus api={api} />
        <div className="flex gap-3 border-t border-line pt-3">
          <a href="/docs" target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-ink-2 hover:text-accent">
            <BookOpen className="size-3.5" aria-hidden /> Swagger
          </a>
          <a
            href={MLFLOW_URL}
            target="_blank"
            rel="noopener noreferrer"
            title="MLflow UI do docker compose (porta 5050)"
            className="inline-flex items-center gap-1 text-ink-2 hover:text-accent"
          >
            <ExternalLink className="size-3.5" aria-hidden /> MLflow
          </a>
        </div>
      </div>
    </aside>
  );
}

function RoundLink({ href, label, children }: { href: string; label: string; children: ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={label}
      title={label}
      className="grid size-10 place-items-center rounded-full border border-line bg-surface text-ink-2 transition hover:bg-canvas hover:text-accent"
    >
      {children}
    </a>
  );
}

const IS_MAC = typeof navigator !== "undefined" && /mac|iphone|ipad/i.test(navigator.platform || navigator.userAgent);

/** Desktop top bar: section search (combobox, ⌘K / Ctrl+K), round shortcut buttons and the API status chip. */
export function Topbar({ onTab, onNewChat, api }: NavProps & { api: ApiState }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const returnTo = useRef<HTMLElement | null>(null); // what had focus before ⌘K, so Enter and Esc can give it back
  const matches = TABS.filter(({ label }) => label.toLowerCase().includes(query.trim().toLowerCase()));
  const current = Math.min(active, Math.max(matches.length - 1, 0));

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        const active = document.activeElement;
        if (active instanceof HTMLElement && active !== input.current) returnTo.current = active;
        input.current?.focus();
        setOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Focus goes back to where it was; if that is gone or hidden, to the chat question box. Runs after the tab change
  // has rendered, because the chat is hidden while another section is open.
  const giveFocusBack = () => {
    const saved = returnTo.current;
    returnTo.current = null;
    window.setTimeout(() => {
      const question = document.getElementById("question");
      const candidates = [saved, question].map((el) => (el ? { el, usable: el.isConnected && el.getClientRects().length > 0 } : null));
      pickFocusTarget(candidates)?.el.focus();
    }, 0);
  };

  const go = (id: Tab) => {
    onTab(id);
    setQuery("");
    setActive(0);
    setOpen(false);
    input.current?.blur();
    giveFocusBack();
  };

  const { state, label } = overall(api);
  const dot = { ok: "bg-ok", warn: "bg-warn", bad: "bg-bad", wait: "bg-line-strong" }[state];

  return (
    <header className="hidden h-[72px] shrink-0 items-center justify-between gap-4 border-b border-line bg-sidebar px-6 md:flex">
      <div
        ref={box}
        className="relative w-full max-w-sm"
        onBlur={(event) => {
          if (!box.current?.contains(event.relatedTarget as Node | null)) setOpen(false);
        }}
      >
        <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
        <input
          ref={input}
          role="combobox"
          aria-expanded={open}
          aria-controls="section-search-list"
          aria-autocomplete="list"
          aria-activedescendant={open && matches.length ? `section-option-${matches[current].id}` : undefined}
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setActive(0);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown") {
              event.preventDefault();
              setOpen(true);
              setActive((current + 1) % Math.max(matches.length, 1));
            } else if (event.key === "ArrowUp") {
              event.preventDefault();
              setOpen(true);
              setActive((current - 1 + matches.length) % Math.max(matches.length, 1));
            } else if (event.key === "Enter" && open && matches[current]) {
              event.preventDefault();
              go(matches[current].id);
            } else if (event.key === "Escape") {
              event.preventDefault(); // handled here: keeps Esc from also closing the steps drawer
              setOpen(false);
              event.currentTarget.blur();
              giveFocusBack();
            }
          }}
          placeholder="Ir para uma seção…"
          aria-label="Buscar seção"
          className="h-10 w-full rounded-lg border border-line bg-surface pr-16 pl-9 text-sm outline-none placeholder:text-ink-3 focus:border-accent"
        />
        <kbd className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 rounded-md border border-line bg-canvas px-1.5 py-0.5 text-xs text-ink-3">
          {IS_MAC ? "⌘ K" : "Ctrl K"}
        </kbd>
        <ul
          id="section-search-list"
          role="listbox"
          aria-label="Seções"
          hidden={!open}
          className="absolute z-20 mt-2 w-full overflow-hidden rounded-xl border border-line bg-surface p-1 shadow-hover"
        >
          {matches.length === 0 && (
            <li role="presentation" className="px-3 py-2 text-sm text-ink-3">
              Nada encontrado
            </li>
          )}
          {matches.map(({ id, label: name, icon: Icon }, index) => (
            <li
              key={id}
              id={`section-option-${id}`}
              role="option"
              aria-selected={index === current}
              onMouseEnter={() => setActive(index)}
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => go(id)}
              className={`flex cursor-pointer items-center gap-2.5 rounded-lg px-3 py-2 text-sm ${
                index === current ? "bg-accent-soft text-accent" : "text-ink-2"
              }`}
            >
              <Icon className="size-4" aria-hidden />
              {name}
            </li>
          ))}
        </ul>
      </div>
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onNewChat}
          aria-label="Nova conversa"
          title="Nova conversa"
          className="grid size-10 place-items-center rounded-full border border-line bg-surface text-ink-2 transition hover:bg-canvas hover:text-accent"
        >
          <SquarePen className="size-[18px]" aria-hidden />
        </button>
        <RoundLink href="/docs" label="Swagger">
          <BookOpen className="size-[18px]" aria-hidden />
        </RoundLink>
        <RoundLink href={MLFLOW_URL} label="MLflow">
          <ExternalLink className="size-[18px]" aria-hidden />
        </RoundLink>
        <span className="ml-2 inline-flex h-10 items-center gap-2 rounded-full border border-line bg-surface px-4 text-sm text-ink-2">
          <span className={`size-2 rounded-full ${dot}`} />
          {label}
        </span>
      </div>
    </header>
  );
}

/** Small screens: brand, section buttons and new chat in a top bar. */
export function MobileHeader({ tab, onTab, onNewChat }: NavProps) {
  return (
    <header className="border-b border-line bg-sidebar px-3 py-2.5 md:hidden">
      <div className="flex items-center justify-between">
        <Brand />
        <button type="button" onClick={onNewChat} aria-label="Nova conversa" className="grid size-10 place-items-center rounded-full border border-line text-ink-2 hover:bg-canvas">
          <SquarePen className="size-4" aria-hidden />
        </button>
      </div>
      <nav className="mt-2 flex gap-1 overflow-x-auto" aria-label="Seções">
        {TABS.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            onClick={() => onTab(id)}
            aria-current={tab === id ? "page" : undefined}
            className={`shrink-0 rounded-lg px-3 py-1.5 text-sm ${tab === id ? "bg-accent font-medium text-on-accent" : "text-ink-2"}`}
          >
            {label}
          </button>
        ))}
      </nav>
    </header>
  );
}
