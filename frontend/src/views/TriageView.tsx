import { LoaderCircle, Tags } from "lucide-react";
import { useRef, useState } from "react";

import { Bar, Card, CountUp, SectionTitle } from "../components/ui";
import { api, errorMessage, type ErrorBody, type TriageResponse } from "../lib/api";
import { MAX_CHARS, pct } from "../lib/labels";
import { d, gsap, useGSAP } from "../lib/motion";

const SAMPLES = [
  "Our VPN keeps disconnecting every few minutes since the last firmware update of the router.",
  "I was charged twice on my last invoice, please refund me.",
  "I would like a quote for 50 licenses for my company.",
  "The checkout page returns error 500 for every customer since this morning.",
];

function Ring({ value }: { value: number }) {
  const circle = useRef<SVGCircleElement>(null);
  const r = 52;
  const length = 2 * Math.PI * r;
  useGSAP(
    () => {
      gsap.fromTo(circle.current, { strokeDashoffset: length }, { strokeDashoffset: length * (1 - value), duration: d(1.2), ease: "power3.out" });
    },
    { dependencies: [value] },
  );
  return (
    <div className="relative size-36">
      <svg viewBox="0 0 120 120" className="size-full -rotate-90">
        <defs>
          <linearGradient id="ring" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#38bdf8" />
            <stop offset="0.5" stopColor="#6366f1" />
            <stop offset="1" stopColor="#a855f7" />
          </linearGradient>
        </defs>
        <circle cx="60" cy="60" r={r} fill="none" stroke="rgb(255 255 255 / 0.07)" strokeWidth="10" />
        <circle
          ref={circle}
          cx="60"
          cy="60"
          r={r}
          fill="none"
          stroke="url(#ring)"
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={length}
          strokeDashoffset={length}
        />
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div>
          <div className="text-2xl font-semibold">
            <CountUp value={value * 100} digits={1} />%
          </div>
          <div className="text-[11px] text-ink-400">confiança</div>
        </div>
      </div>
    </div>
  );
}

export function TriageView() {
  const [text, setText] = useState(SAMPLES[0]);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ code: number; body: TriageResponse | ErrorBody; ms: number } | null>(null);
  const panel = useRef<HTMLDivElement>(null);
  const latest = useRef(0);

  useGSAP(
    () => {
      if (result) gsap.from(".fade", { opacity: 0, y: 12, duration: d(0.5), stagger: d(0.06), ease: "power2.out" });
    },
    { scope: panel, dependencies: [result] },
  );

  async function run(value = text) {
    if (busy) return;
    const request = ++latest.current; // only the latest request may update the panel
    setBusy(true);
    let next: typeof result;
    try {
      next = await api.triage(value);
    } catch {
      next = { code: 0, body: { detail: "Não foi possível falar com a API." }, ms: 0 };
    }
    if (request === latest.current) {
      setResult(next);
      setBusy(false);
    }
  }

  const ok = result && result.code === 200 ? (result.body as TriageResponse) : null;

  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <Card className="p-5">
        <SectionTitle icon={<Tags className="size-4 text-brand-400" />}>Triagem do chamado</SectionTitle>
        <p className="mt-1 text-sm text-ink-400">
          Modelo clássico da etapa 1: TF-IDF de palavras e regressão logística, treinado com tickets públicos e registrado no MLflow
          como <span className="text-ink-100">champion</span>.
        </p>
        <textarea
          value={text}
          onChange={(event) => setText(event.target.value)}
          rows={6}
          maxLength={1200}
          className="mt-4 w-full resize-none rounded-xl bg-ink-950/70 p-3 text-sm text-ink-100 ring-1 ring-inset ring-white/10 focus:ring-brand-500/60 focus:outline-none"
          aria-label="Texto do chamado"
        />
        <div className="mt-2 flex items-center justify-between">
          <span className="text-xs text-ink-400 tabular-nums">
            {text.trim().length}/{MAX_CHARS}
          </span>
          <button
            type="button"
            disabled={busy}
            onClick={() => run()}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-br from-brand-400 via-brand-500 to-brand-600 px-4 py-2 text-sm font-medium text-white shadow-lg shadow-brand-500/30 transition hover:brightness-110 disabled:opacity-50"
          >
            {busy && <LoaderCircle className="size-4 animate-spin" aria-hidden />}
            Classificar
          </button>
        </div>
        <div className="mt-5 text-xs font-medium tracking-wider text-ink-400 uppercase">Experimente</div>
        <div className="mt-2 grid gap-1.5">
          {SAMPLES.map((sample) => (
            <button
              key={sample}
              type="button"
              disabled={busy}
              onClick={() => {
                setText(sample);
                run(sample);
              }}
              className="rounded-xl px-3 py-2 text-left text-sm text-ink-300 transition hover:bg-white/6 hover:text-ink-100"
            >
              {sample}
            </button>
          ))}
        </div>
      </Card>

      <Card className="p-6">
        <div ref={panel}>
          {!result && (
            <div className="grid h-full min-h-72 place-items-center text-center text-sm text-ink-400">
              Clique em Classificar para ver a fila prevista e as alternativas.
            </div>
          )}
          {result && !ok && (
            <div className="fade rounded-xl bg-bad/10 p-4 text-sm text-bad ring-1 ring-inset ring-bad/30">
              HTTP {result.code} · {errorMessage(result.body as ErrorBody)}
            </div>
          )}
          {ok && (
            <div>
              <div className="fade flex flex-wrap items-center gap-6">
                <Ring value={ok.confidence} />
                <div>
                  <div className="text-xs font-medium tracking-wider text-ink-400 uppercase">Fila prevista</div>
                  <div className="text-gradient text-3xl font-semibold">{ok.category}</div>
                  <div className="mt-1 text-xs text-ink-400">
                    {ok.model_name} · versão {ok.model_version ?? "—"} do registry · {result?.ms} ms
                  </div>
                </div>
              </div>
              <div className="fade mt-6 text-xs font-medium tracking-wider text-ink-400 uppercase">Probabilidade por fila</div>
              <div className="mt-3 space-y-3">
                {[{ category: ok.category, probability: ok.confidence }, ...ok.alternatives].map((item, index) => (
                  <div key={item.category} className="fade grid grid-cols-[180px_1fr_56px] items-center gap-3 text-sm">
                    <span className={`truncate ${index === 0 ? "text-ink-100" : "text-ink-300"}`} title={item.category}>
                      {item.category}
                    </span>
                    <Bar value={item.probability} className="h-2" />
                    <span className="text-right text-ink-400 tabular-nums">{pct(item.probability)}</span>
                  </div>
                ))}
              </div>
              <p className="fade mt-6 text-xs leading-5 text-ink-400">
                O texto é mascarado (e-mail, telefone, URL) com a mesma limpeza do treino antes de chegar ao modelo. No /chat, as
                filas técnicas seguem para o RAG e as demais são encaminhadas sem chamar o LLM.
              </p>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}
