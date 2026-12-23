import { X } from "lucide-react";
import { useEffect, useRef } from "react";

import { nextTrapIndex } from "../lib/focus";
import { d, gsap, useGSAP } from "../lib/motion";
import { STEPS, type StepState, type StepView } from "../lib/pipeline";
import { StateIcon } from "./ui";

const NOTE: Record<StepState, string> = {
  idle: "text-ink-3",
  run: "text-accent",
  ok: "text-ok",
  warn: "text-warn",
  bad: "text-bad",
  skip: "text-ink-3",
};

/** The 8 stages the selected message went through: a side panel on wide screens, a drawer on smaller ones. */
export function Inspector({ steps, runKey, onClose }: { steps: StepView[]; runKey: string; onClose: () => void }) {
  const root = useRef<HTMLElement>(null);
  useGSAP(
    () => {
      gsap.fromTo(".step", { opacity: 0.3 }, { opacity: 1, duration: d(0.25), stagger: d(0.06), ease: "none" });
    },
    { scope: root, dependencies: [runKey] },
  );
  // Below the xl breakpoint the panel is a modal drawer: focus moves into it, Tab stays inside, and Esc (or closing)
  // gives focus back to what opened it. On wide screens it is a side panel and none of this applies.
  useEffect(() => {
    const wide = window.matchMedia("(min-width: 1280px)");
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const focusable = () =>
      Array.from(root.current?.querySelectorAll<HTMLElement>('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])') ?? []);
    if (!wide.matches) focusable()[0]?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        onClose();
      } else if (event.key === "Tab" && !wide.matches) {
        const items = focusable();
        const target = nextTrapIndex(items.indexOf(document.activeElement as HTMLElement), items.length, event.shiftKey);
        if (target >= 0) {
          event.preventDefault();
          items[target].focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      if (!wide.matches && opener?.isConnected) opener.focus();
    };
  }, [onClose]);
  return (
    <>
      <div aria-hidden onClick={onClose} className="fixed inset-0 z-30 bg-overlay backdrop-blur-sm xl:hidden" />
      <aside
        ref={root}
        className="fixed inset-y-0 right-0 z-40 flex w-80 max-w-[88vw] shrink-0 flex-col overflow-y-auto border-l border-line bg-surface shadow-hover xl:static xl:z-auto xl:shadow-none"
        aria-label="Etapas da resposta"
      >
        <div className="flex items-start justify-between gap-3 border-b border-line px-5 py-4">
          <div>
            <h2 className="text-base font-semibold">Etapas da resposta</h2>
            <p className="mt-0.5 text-xs text-ink-3">O que a API fez com a mensagem selecionada.</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Fechar etapas"
            className="grid size-8 place-items-center rounded-full border border-line text-ink-2 transition hover:bg-canvas hover:text-ink"
          >
            <X className="size-4" aria-hidden />
          </button>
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
    </>
  );
}
