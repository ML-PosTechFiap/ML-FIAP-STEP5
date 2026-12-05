import { Activity, BookOpen, ExternalLink, Layers, MessageSquare, Sparkles, Tags, type LucideIcon } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { api, type Health } from "../lib/api";
import { d, gsap } from "../lib/motion";

export type Tab = "copilot" | "triage" | "drift" | "project";

const TABS: { id: Tab; label: string; icon: LucideIcon }[] = [
  { id: "copilot", label: "Copilot", icon: MessageSquare },
  { id: "triage", label: "Triagem", icon: Tags },
  { id: "drift", label: "Observabilidade", icon: Activity },
  { id: "project", label: "Projeto", icon: Layers },
];

function Pill({ state, children }: { state: "ok" | "warn" | "bad" | "wait"; children: string }) {
  const dot = { ok: "bg-ok shadow-ok", warn: "bg-warn shadow-warn", bad: "bg-bad shadow-bad", wait: "bg-ink-400 shadow-transparent" }[state];
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-white/5 px-2.5 py-1 text-[11px] text-ink-300 ring-1 ring-white/10">
      <span className={`size-1.5 rounded-full shadow-[0_0_8px] ${dot}`} />
      {children}
    </span>
  );
}

export function TopBar({ tab, onTab }: { tab: Tab; onTab: (tab: Tab) => void }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(false);
  const nav = useRef<HTMLDivElement>(null);
  const indicator = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    api
      .health()
      .then((result) => (result.code === 200 ? setHealth(result.body as Health) : setDown(true)))
      .catch(() => setDown(true));
  }, []);

  // Sliding highlight behind the active tab.
  useLayoutEffect(() => {
    const button = nav.current?.querySelector<HTMLElement>(`[data-tab="${tab}"]`);
    if (!button || !indicator.current) return;
    gsap.to(indicator.current, { x: button.offsetLeft, width: button.offsetWidth, duration: d(0.45), ease: "power3.out" });
  }, [tab]);

  return (
    <header className="sticky top-0 z-30 border-b border-white/6 bg-ink-950/70 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-6 gap-y-3 px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="relative grid size-10 place-items-center rounded-xl bg-gradient-to-br from-brand-400 via-brand-500 to-brand-600 shadow-lg shadow-brand-500/40">
            <Sparkles className="size-5 text-white" aria-hidden />
          </div>
          <div className="leading-tight">
            <div className="font-semibold tracking-tight">Support Copilot</div>
            <div className="text-[11px] text-ink-400">Datathon MLET · FIAP Pós-Tech</div>
          </div>
        </div>

        <nav ref={nav} className="relative flex rounded-xl bg-white/5 p-1 ring-1 ring-white/10" aria-label="Seções">
          <span ref={indicator} aria-hidden className="absolute top-1 bottom-1 left-0 rounded-lg bg-gradient-to-br from-brand-500/35 to-brand-600/30 ring-1 ring-brand-500/40" />
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              data-tab={id}
              aria-label={label}
              onClick={() => onTab(id)}
              aria-current={tab === id ? "page" : undefined}
              className={`relative z-10 inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm transition ${
                tab === id ? "text-white" : "text-ink-300 hover:text-ink-100"
              }`}
            >
              <Icon className="size-4" aria-hidden />
              <span className="hidden sm:inline">{label}</span>
            </button>
          ))}
        </nav>

        <div className="ml-auto flex flex-wrap items-center gap-2">
          {down && <Pill state="bad">API fora do ar</Pill>}
          {!down && !health && <Pill state="wait">Conectando…</Pill>}
          {health && (
            <>
              <Pill state={health.model_loaded ? "ok" : "bad"}>
                {health.model_loaded ? `${health.model_name} v${health.model_version ?? "?"}` : "Modelo ausente"}
              </Pill>
              <Pill state={health.rag_ready ? "ok" : "bad"}>{health.rag_ready ? `${health.manual_chunks} trechos do manual` : "RAG indisponível"}</Pill>
              <Pill state={health.llm_configured ? "ok" : "warn"}>{health.llm_configured ? "LLM conectado" : "LLM sem chave"}</Pill>
            </>
          )}
          <a href="/docs" target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-ink-300 transition hover:text-ink-100">
            <BookOpen className="size-3.5" aria-hidden /> Swagger
          </a>
          <a
            href="http://localhost:5050"
            target="_blank"
            rel="noopener noreferrer"
            title="MLflow UI do docker compose (porta 5050)"
            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-ink-300 transition hover:text-ink-100"
          >
            <ExternalLink className="size-3.5" aria-hidden /> MLflow
          </a>
        </div>
      </div>
    </header>
  );
}
