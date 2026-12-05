import { Activity, BookOpen, ExternalLink, Layers, LifeBuoy, MessageSquare, SquarePen, Tags, type LucideIcon } from "lucide-react";

import type { Health } from "../lib/api";

export type Tab = "copilot" | "triage" | "drift" | "project";

export const TABS: { id: Tab; label: string; icon: LucideIcon }[] = [
  { id: "copilot", label: "Copilot", icon: MessageSquare },
  { id: "triage", label: "Triagem", icon: Tags },
  { id: "drift", label: "Observabilidade", icon: Activity },
  { id: "project", label: "Projeto", icon: Layers },
];

export interface ApiState {
  health: Health | null;
  down: boolean;
}

function Status({ state, children }: { state: "ok" | "warn" | "bad" | "wait"; children: string }) {
  const color = { ok: "bg-ok", warn: "bg-warn", bad: "bg-bad", wait: "bg-line-strong" }[state];
  return (
    <div className="flex items-center gap-2 text-ink-2">
      <span className={`size-1.5 shrink-0 rounded-full ${color}`} />
      <span className="truncate">{children}</span>
    </div>
  );
}

function ApiStatus({ api }: { api: ApiState }) {
  const { health, down } = api;
  if (down) return <Status state="bad">API fora do ar</Status>;
  if (!health) return <Status state="wait">Conectando à API…</Status>;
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
      <div className="grid size-8 place-items-center rounded-lg bg-accent text-on-accent">
        <LifeBuoy className="size-4" aria-hidden />
      </div>
      <div className="leading-tight">
        <div className="text-sm font-semibold">Support Copilot</div>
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
      <div className="px-4 pt-4 pb-3">
        <Brand />
      </div>
      <div className="px-3">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2 rounded-lg border border-line-strong bg-surface px-3 py-2 text-sm text-ink transition hover:bg-canvas"
        >
          <SquarePen className="size-4 text-ink-2" aria-hidden />
          Nova conversa
        </button>
      </div>
      <nav className="mt-5 space-y-0.5 px-3" aria-label="Seções">
        <div className="px-2 pb-1.5 font-mono text-[11px] font-medium tracking-wider text-ink-3 uppercase">Demonstração</div>
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => onTab(id)}
            aria-current={tab === id ? "page" : undefined}
            className={`flex w-full items-center gap-2.5 rounded-lg px-2 py-1.5 text-sm transition ${
              tab === id ? "bg-line font-medium text-ink" : "text-ink-2 hover:bg-line/60 hover:text-ink"
            }`}
          >
            <Icon className="size-4" aria-hidden />
            {label}
          </button>
        ))}
      </nav>
      <div className="mt-auto space-y-2 border-t border-line px-4 py-4 text-xs">
        <div className="pb-1 font-mono text-[11px] font-medium tracking-wider text-ink-3 uppercase">Estado da API</div>
        <ApiStatus api={api} />
        <div className="flex gap-3 pt-2">
          <a href="/docs" target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-ink-2 hover:text-accent">
            <BookOpen className="size-3.5" aria-hidden /> Swagger
          </a>
          <a
            href="http://localhost:5050"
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

/** Small screens: brand, section buttons and new chat in a top bar. */
export function MobileHeader({ tab, onTab, onNewChat }: NavProps) {
  return (
    <header className="border-b border-line bg-sidebar px-3 py-2.5 md:hidden">
      <div className="flex items-center justify-between">
        <Brand />
        <button type="button" onClick={onNewChat} aria-label="Nova conversa" className="rounded-lg p-2 text-ink-2 hover:bg-line">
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
            className={`shrink-0 rounded-md px-2.5 py-1 text-sm ${tab === id ? "bg-line font-medium text-ink" : "text-ink-2"}`}
          >
            {label}
          </button>
        ))}
      </nav>
    </header>
  );
}
