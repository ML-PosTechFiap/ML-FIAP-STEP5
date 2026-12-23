import { LoaderCircle, Percent, Tag, Timer } from "lucide-react";
import { useRef, useState } from "react";

import { Bar, Card, KpiCard, Label, PageHeader, SectionHeader } from "../components/ui";
import { api, errorMessage, type ErrorBody, type TriageResponse } from "../lib/api";
import { MAX_CHARS, pct } from "../lib/labels";

const SAMPLES = [
  "Our VPN keeps disconnecting every few minutes since the last firmware update of the router.",
  "I was charged twice on my last invoice, please refund me.",
  "I would like a quote for 50 licenses for my company.",
  "The checkout page returns error 500 for every customer since this morning.",
];

type Result = { code: number; body: TriageResponse | ErrorBody; ms: number };

export function TriageView() {
  const [text, setText] = useState(SAMPLES[0]);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const latest = useRef(0);

  async function run(value = text) {
    if (busy) return;
    const request = ++latest.current; // only the latest request may update the panel
    setBusy(true);
    let next: Result;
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
    <>
      <PageHeader
        title="Triagem"
        description="O classificador da etapa 1 (o champion registrado no MLflow; veja o modelo e as métricas na tela Qualidade) classifica o chamado na fila certa. No Copilot, as filas técnicas seguem para o RAG e as demais são encaminhadas sem chamar o LLM."
      />
      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5">
          <SectionHeader icon={Tag} title="Texto do chamado" />
          <label htmlFor="ticket" className="sr-only">
            Texto do chamado
          </label>
          <textarea
            id="ticket"
            value={text}
            onChange={(event) => setText(event.target.value)}
            rows={5}
            maxLength={1200}
            className="w-full resize-none rounded-lg border border-line-strong bg-surface p-3 text-sm leading-6 outline-none placeholder:text-ink-3 focus:border-accent focus:shadow-pop"
          />
          <div className="mt-2 flex items-center justify-between">
            <span className="text-xs text-ink-3 tabular-nums">
              {text.trim().length}/{MAX_CHARS}
            </span>
            <button
              type="button"
              disabled={busy}
              onClick={() => run()}
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-sm font-medium text-on-accent shadow-pop transition hover:bg-accent-strong disabled:bg-line disabled:text-ink-3 disabled:shadow-none"
            >
              {busy && <LoaderCircle className="size-4 animate-spin" aria-hidden />}
              Classificar
            </button>
          </div>
          <div className="mt-6">
            <Label>Exemplos</Label>
            <div className="mt-2 divide-y divide-line overflow-hidden rounded-lg border border-line">
              {SAMPLES.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    setText(sample);
                    run(sample);
                  }}
                  className="block w-full px-3.5 py-2.5 text-left text-sm text-ink-2 transition hover:bg-accent-soft hover:text-accent disabled:opacity-60"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        </Card>

        <Card className="p-5">
          {!result && <div className="grid h-full min-h-64 place-items-center text-sm text-ink-3">O resultado aparece aqui.</div>}
          {result && !ok && (
            <div className="rounded-lg border border-bad/20 bg-bad-soft px-3.5 py-2.5 text-sm text-bad">
              HTTP {result.code} · {errorMessage(result.body as ErrorBody)}
            </div>
          )}
          {ok && result && (
            <div>
              <Label>Fila prevista</Label>
              <div className="mt-1 text-xl font-semibold tracking-tight">{ok.category}</div>
              <div className="mt-1 text-xs text-ink-2">
                {ok.model_name} versão {ok.model_version ?? "—"} do registry
              </div>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <KpiCard icon={Percent} tone="ok" label="Confiança" value={pct(ok.confidence)} />
                <KpiCard icon={Timer} tone="info" label="Tempo de resposta" value={result.ms} unit="ms" />
              </div>
              <div className="mt-6">
                <Label>Probabilidade por fila</Label>
                <div className="mt-3 space-y-3">
                  {[{ category: ok.category, probability: ok.confidence }, ...ok.alternatives].map((item, index) => (
                    <div key={item.category} className="grid grid-cols-[170px_1fr_52px] items-center gap-3 text-sm">
                      <span className={`truncate ${index === 0 ? "font-medium text-ink" : "text-ink-2"}`} title={item.category}>
                        {item.category}
                      </span>
                      <Bar value={item.probability} />
                      <span className="text-right text-xs text-ink-3 tabular-nums">{pct(item.probability)}</span>
                    </div>
                  ))}
                </div>
              </div>
              <p className="mt-6 text-xs leading-5 text-ink-3">
                Antes do modelo, o texto passa pela mesma limpeza do treino, que mascara e-mails, telefones e URLs.
              </p>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
