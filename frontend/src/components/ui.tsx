import { CircleCheck, CircleMinus, CircleX, Info, LoaderCircle, TriangleAlert } from "lucide-react";
import { useRef, type ReactNode } from "react";

import type { Tone } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";
import type { StepState } from "../lib/pipeline";

export const TONE_TEXT: Record<Tone, string> = {
  ok: "text-ok",
  warn: "text-warn",
  bad: "text-bad",
  info: "text-info",
};

const TONE_BADGE: Record<Tone, string> = {
  ok: "bg-ok/10 text-ok ring-ok/25",
  warn: "bg-warn/10 text-warn ring-warn/25",
  bad: "bg-bad/10 text-bad ring-bad/25",
  info: "bg-info/10 text-info ring-info/25",
};

export function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${TONE_BADGE[tone]}`}>
      {children}
    </span>
  );
}

export function Chip({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <span className={`inline-flex items-center gap-1 rounded-md bg-white/5 px-2 py-0.5 text-xs text-ink-300 ring-1 ring-inset ring-white/10 ${className}`}>
      {children}
    </span>
  );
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
      return <LoaderCircle className={`${className} animate-spin text-brand-400`} aria-hidden />;
    case "skip":
      return <CircleMinus className={`${className} text-ink-600`} aria-hidden />;
    default:
      return <Info className={`${className} text-ink-600`} aria-hidden />;
  }
}

/** Horizontal bar that grows to `value` (0..1) when it mounts or changes. */
export function Bar({ value, className = "", tone = "brand" }: { value: number; className?: string; tone?: "brand" | "bad" | "ok" }) {
  const fill = useRef<HTMLDivElement>(null);
  const color =
    tone === "bad" ? "from-bad/70 to-bad" : tone === "ok" ? "from-ok/70 to-ok" : "from-brand-400 via-brand-500 to-brand-600";
  useGSAP(
    () => {
      gsap.fromTo(fill.current, { scaleX: 0 }, { scaleX: Math.max(0, Math.min(1, value)), duration: d(0.9), ease: "power3.out" });
    },
    { dependencies: [value] },
  );
  return (
    <div className={`h-1.5 overflow-hidden rounded-full bg-white/7 ${className}`}>
      <div ref={fill} className={`h-full origin-left rounded-full bg-gradient-to-r ${color}`} style={{ transform: "scaleX(0)" }} />
    </div>
  );
}

/** Number that counts up to `value`. */
export function CountUp({ value, digits = 0, className = "" }: { value: number; digits?: number; className?: string }) {
  const node = useRef<HTMLSpanElement>(null);
  useGSAP(
    () => {
      const state = { n: 0 };
      gsap.to(state, {
        n: value,
        duration: d(1.2),
        ease: "power2.out",
        onUpdate: () => {
          if (node.current) node.current.textContent = state.n.toFixed(digits).replace(".", ",");
        },
      });
    },
    { dependencies: [value] },
  );
  return (
    <span ref={node} className={className}>
      {(0).toFixed(digits).replace(".", ",")}
    </span>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`glass rounded-2xl ${className}`}>{children}</section>;
}

export function SectionTitle({ icon, children, aside }: { icon?: ReactNode; children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <h2 className="flex items-center gap-2 text-sm font-semibold tracking-wide text-ink-100">
        {icon}
        {children}
      </h2>
      {aside}
    </div>
  );
}
