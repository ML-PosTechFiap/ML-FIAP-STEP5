import { Circle, CircleCheck, CircleMinus, CircleX, LoaderCircle, TriangleAlert } from "lucide-react";
import { useRef, type ReactNode } from "react";

import type { Tone } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";
import type { StepState } from "../lib/pipeline";

const TONE_BADGE: Record<Tone, string> = {
  ok: "bg-ok-soft text-ok",
  warn: "bg-warn-soft text-warn",
  bad: "bg-bad-soft text-bad",
  info: "bg-info-soft text-info",
};

export function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ${TONE_BADGE[tone]}`}>{children}</span>;
}

export function StateIcon({ state, className = "size-4" }: { state: StepState; className?: string }) {
  switch (state) {
    case "ok":
      return <CircleCheck className={`${className} text-ok`} aria-hidden />;
    case "warn":
      return <TriangleAlert className={`${className} text-warn`} aria-hidden />;
    case "bad":
      return <CircleX className={`${className} text-bad`} aria-hidden />;
    case "run":
      return <LoaderCircle className={`${className} animate-spin text-accent`} aria-hidden />;
    case "skip":
      return <CircleMinus className={`${className} text-line-strong`} aria-hidden />;
    default:
      return <Circle className={`${className} text-line-strong`} aria-hidden />;
  }
}

const clamp = (value: number) => Math.max(0, Math.min(1, value));

/** Thin horizontal bar that grows to `value` (0..1). */
export function Bar({ value, tone = "accent", className = "" }: { value: number; tone?: "accent" | "ok" | "bad"; className?: string }) {
  const fill = useRef<HTMLDivElement>(null);
  const color = { accent: "bg-accent", ok: "bg-ok", bad: "bg-bad" }[tone];
  useGSAP(
    () => {
      gsap.fromTo(fill.current, { scaleX: 0 }, { scaleX: clamp(value), duration: d(0.6), ease: "power2.out" });
    },
    { dependencies: [value] },
  );
  return (
    <div className={`h-1.5 overflow-hidden rounded-full bg-line ${className}`}>
      <div ref={fill} className={`h-full origin-left rounded-full ${color}`} style={{ transform: `scaleX(${clamp(value)})` }} />
    </div>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`rounded-xl border border-line bg-surface ${className}`}>{children}</section>;
}

export function PageHeader({ title, description, aside }: { title: string; description: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-2xl">
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        <p className="mt-1.5 text-[15px] leading-6 text-ink-2">{description}</p>
      </div>
      {aside}
    </div>
  );
}

export function Label({ children }: { children: ReactNode }) {
  return <div className="font-mono text-[11px] font-medium tracking-wider text-ink-3 uppercase">{children}</div>;
}
