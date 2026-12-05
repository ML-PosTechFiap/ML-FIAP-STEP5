import { useRef } from "react";

import { d, gsap, useGSAP } from "../lib/motion";
import { STEPS, type StepState, type StepView } from "../lib/pipeline";
import { StateIcon } from "./ui";

const NOTE: Record<StepState, string> = {
  idle: "text-ink-3",
  run: "text-pine",
  ok: "text-ok",
  warn: "text-warn",
  bad: "text-bad",
  skip: "text-ink-3",
};

/** Right panel: the 8 stages the selected message went through. */
export function Inspector({ steps, runKey }: { steps: StepView[]; runKey: string }) {
  const root = useRef<HTMLElement>(null);
  useGSAP(
    () => {
      gsap.fromTo(".step", { opacity: 0.3 }, { opacity: 1, duration: d(0.25), stagger: d(0.06), ease: "none" });
    },
    { scope: root, dependencies: [runKey] },
  );
  return (
    <aside ref={root} className="hidden w-80 shrink-0 flex-col overflow-y-auto border-l border-line bg-surface xl:flex" aria-label="Etapas da resposta">
      <div className="border-b border-line px-5 py-3.5">
        <h2 className="text-sm font-semibold">Etapas da resposta</h2>
        <p className="mt-0.5 text-xs text-ink-3">O que a API fez com a mensagem selecionada.</p>
      </div>
      <ol className="px-5 py-5">
        {STEPS.map((def, index) => {
          const view = steps[index];
          return (
            <li key={def.id} className="step relative flex gap-3 pb-5 last:pb-0">
              {index < STEPS.length - 1 && <span aria-hidden className="absolute top-6 bottom-0 left-[9px] w-px bg-line" />}
              <StateIcon state={view.state} className="relative z-10 mt-0.5 size-[19px] shrink-0 bg-surface" />
              <div className="min-w-0">
                <div className={`text-sm font-medium ${view.state === "skip" ? "text-ink-3" : "text-ink"}`}>{def.title}</div>
                <div className="text-xs leading-5 text-ink-3">{def.detail}</div>
                {view.note && <div className={`mt-0.5 text-xs font-medium ${NOTE[view.state]}`}>{view.note}</div>}
              </div>
            </li>
          );
        })}
      </ol>
    </aside>
  );
}
