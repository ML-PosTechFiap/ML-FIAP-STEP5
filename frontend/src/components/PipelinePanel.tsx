import { Bot, FileSearch, GitBranch, Lock, ShieldAlert, ShieldCheck, Tags, Workflow, type LucideIcon } from "lucide-react";
import { useRef } from "react";

import { d, gsap, useGSAP } from "../lib/motion";
import { STEPS, type StepId, type StepState, type StepView } from "../lib/pipeline";
import { Card, SectionTitle, StateIcon } from "./ui";

const ICONS: Record<StepId, LucideIcon> = {
  validation: ShieldCheck,
  input: ShieldAlert,
  pii: Lock,
  triage: Tags,
  routing: GitBranch,
  rag: FileSearch,
  llm: Bot,
  output: ShieldCheck,
};

const NODE: Record<StepState, string> = {
  idle: "bg-ink-800 text-ink-400 ring-white/10",
  run: "bg-brand-500/15 text-brand-400 ring-brand-500/40",
  ok: "bg-ok/12 text-ok ring-ok/35",
  warn: "bg-warn/12 text-warn ring-warn/35",
  bad: "bg-bad/15 text-bad ring-bad/45",
  skip: "bg-ink-900 text-ink-600 ring-white/5",
};

const NOTE: Record<StepState, string> = {
  idle: "text-ink-400",
  run: "text-brand-400",
  ok: "text-ok",
  warn: "text-warn",
  bad: "text-bad",
  skip: "text-ink-600",
};

/** The 8 stages a ticket goes through, lit one after the other for the selected answer. */
export function PipelinePanel({ steps, runKey }: { steps: StepView[]; runKey: string }) {
  const root = useRef<HTMLDivElement>(null);
  const reached = steps.reduce((last, step, index) => (step.state !== "skip" && step.state !== "idle" ? index : last), -1);

  useGSAP(
    () => {
      const items = gsap.utils.toArray<HTMLElement>(".step");
      const tl = gsap.timeline();
      tl.fromTo(items, { opacity: 0.35, x: -6 }, { opacity: 1, x: 0, duration: d(0.35), stagger: d(0.09), ease: "power2.out" });
      tl.fromTo(
        ".progress",
        { scaleY: 0 },
        { scaleY: reached < 0 ? 0 : (reached + 0.5) / steps.length, duration: d(0.09 * steps.length + 0.3), ease: "power1.inOut" },
        0,
      );
      tl.fromTo(".step .node", { scale: 0.7 }, { scale: 1, duration: d(0.4), stagger: d(0.09), ease: "back.out(2.5)" }, 0);
    },
    { scope: root, dependencies: [runKey] },
  );

  return (
    <Card className="p-5">
      <div ref={root}>
        <SectionTitle icon={<Workflow className="size-4 text-brand-400" />}>Caminho do chamado</SectionTitle>
        <p className="mt-1 text-xs text-ink-400">O que a API fez com a mensagem selecionada, etapa por etapa.</p>
        <ol className="relative mt-5 space-y-1">
          <span aria-hidden className="absolute top-4 bottom-4 left-[17px] w-px bg-white/8" />
          <span
            aria-hidden
            className="progress absolute top-4 bottom-4 left-[17px] w-px origin-top bg-gradient-to-b from-brand-400 via-brand-500 to-brand-600"
            style={{ transform: "scaleY(0)" }}
          />
          {STEPS.map((def, index) => {
            const view = steps[index];
            const Icon = ICONS[def.id];
            return (
              <li key={def.id} className="step relative flex gap-3 rounded-xl px-1 py-2">
                <span className={`node relative z-10 grid size-9 shrink-0 place-items-center rounded-xl ring-1 ring-inset ${NODE[view.state]}`}>
                  <Icon className="size-4" aria-hidden />
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className={`text-sm font-medium ${view.state === "skip" ? "text-ink-400" : "text-ink-100"}`}>{def.title}</span>
                    <StateIcon state={view.state} />
                  </div>
                  <p className="text-xs text-ink-400">{def.detail}</p>
                  {view.note && <p className={`mt-0.5 truncate text-xs font-medium ${NOTE[view.state]}`}>{view.note}</p>}
                </div>
              </li>
            );
          })}
        </ol>
      </div>
    </Card>
  );
}
