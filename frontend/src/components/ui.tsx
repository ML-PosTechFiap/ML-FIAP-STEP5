import { Circle, CircleCheck, CircleMinus, CircleX, House, LoaderCircle, Minus, TrendingDown, TrendingUp, TriangleAlert, type LucideIcon } from "lucide-react";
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
  return <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${TONE_BADGE[tone]}`}>{children}</span>;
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
  return <section className={`rounded-xl border border-line bg-surface shadow-card ${className}`}>{children}</section>;
}

/** Section card header: icon + title on the left, optional action on the right, thin divider below. */
export function SectionHeader({ icon: Icon, title, action }: { icon?: LucideIcon; title: string; action?: ReactNode }) {
  return (
    <div className="mb-4 flex items-center justify-between gap-3 border-b border-line pb-3">
      <h2 className="flex items-center gap-2 text-base font-semibold">
        {Icon && <Icon className="size-[18px] text-accent" aria-hidden />}
        {title}
      </h2>
      {action}
    </div>
  );
}

/** Round icon holder used by KPI and stage cards. */
export function IconCircle({ icon: Icon, tone = "accent" }: { icon: LucideIcon; tone?: "accent" | "ok" | "warn" | "bad" | "info" }) {
  const color = {
    accent: "bg-accent-soft text-accent",
    ok: "bg-ok-soft text-ok",
    warn: "bg-warn-soft text-warn",
    bad: "bg-bad-soft text-bad",
    info: "bg-info-soft text-info",
  }[tone];
  return (
    <span className={`grid size-10 shrink-0 place-items-center rounded-full ${color}`}>
      <Icon className="size-5" aria-hidden />
    </span>
  );
}

/** Variation chip such as "↗ 5%": green when `good`, red when false, neutral when null. */
export function Delta({ good, children }: { good: boolean | null; children: ReactNode }) {
  const Arrow = good === false ? TrendingDown : good ? TrendingUp : Minus;
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-xs font-medium ${
        good === null ? "border-line bg-canvas text-ink-2" : good ? "border-ok/30 bg-ok-soft text-ok" : "border-bad/30 bg-bad-soft text-bad"
      }`}
    >
      <Arrow className="size-3" aria-hidden />
      {children}
    </span>
  );
}

export function KpiCard({
  icon,
  tone = "accent",
  label,
  value,
  unit,
  delta,
}: {
  icon: LucideIcon;
  tone?: "accent" | "ok" | "warn" | "bad" | "info";
  label: string;
  value: ReactNode;
  unit?: string;
  delta?: ReactNode;
}) {
  return (
    <div className="rounded-xl border border-line bg-gradient-to-b from-accent-soft/70 to-surface p-4 shadow-card transition hover:shadow-hover">
      <IconCircle icon={icon} tone={tone} />
      <div className="mt-4 text-sm text-ink-2">{label}</div>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        <span className="text-[28px] leading-9 font-semibold tracking-tight">{value}</span>
        {unit && <span className="text-sm text-ink-3">{unit}</span>}
        {delta}
      </div>
    </div>
  );
}

export function Breadcrumb({ page }: { page: string }) {
  return (
    <nav aria-label="Você está em" className="flex items-center gap-2 text-sm text-ink-2">
      <House className="size-4" aria-hidden />
      <span>Home</span>
      <span aria-hidden className="text-ink-3">
        /
      </span>
      <span aria-current="page" className="font-medium text-ink">
        {page}
      </span>
    </nav>
  );
}

/** Breadcrumb on the left, page actions on the right, on the same line. */
export function PageBar({ page, actions }: { page: string; actions?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <Breadcrumb page={page} />
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function PageHeader({ title, description, aside }: { title: string; description: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-6">
      <PageBar page={title} actions={aside} />
      <div className="mt-5 max-w-3xl">
        <h1 className="text-[28px] leading-9 font-semibold tracking-tight md:text-[35px] md:leading-[44px]">{title}</h1>
        <p className="mt-2 text-sm leading-6 text-ink-2">{description}</p>
      </div>
    </div>
  );
}

export function Label({ children }: { children: ReactNode }) {
  return <div className="text-xs font-semibold text-ink-2">{children}</div>;
}
