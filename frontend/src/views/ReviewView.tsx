import { ChevronDown, KeyRound, ListChecks, TriangleAlert } from "lucide-react";
import { useEffect, useId, useState, type FormEvent } from "react";

import { Badge, Card, SectionHeader, PageHeader } from "../components/ui";
import { api, errorMessage, type ErrorBody, type FailureGroup, type FailureQueue } from "../lib/api";
import { REASON_LABEL } from "../lib/labels";
import { VOTE_REASON_TEXT, exampleTitle, groupTitle, noTextReason, showTextWarning, summaryRows, typeLabel, typeTone, withGroupDefaults } from "../lib/review";

type Load =
  | { state: "loading" }
  | { state: "auth"; invalid: boolean }
  | { state: "error"; message: string; unavailable: boolean }
  | { state: "ready"; data: FailureQueue };

const dateText = (iso: string | null) => {
  if (!iso) return "—";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
};

function RetryButton({ attempt, onRetry }: { attempt: number; onRetry: () => void }) {
  return (
    <div className="mt-3 flex items-center gap-3">
      <button
        type="button"
        onClick={onRetry}
        className="rounded-lg border border-line-strong bg-surface px-3 py-1.5 text-sm font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        Tentar de novo
      </button>
      <span className="text-xs text-ink-3" aria-live="polite">Tentativa {attempt}</span>
    </div>
  );
}

function TokenForm({ invalid, attempt, onSubmit, onRetry }: { invalid: boolean; attempt: number; onSubmit: (token: string) => void; onRetry: () => void }) {
  const [value, setValue] = useState("");
  const id = useId();
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (value.trim()) onSubmit(value.trim());
  };
  return (
    <div role="alert" className="rounded-xl border border-line bg-surface p-5 shadow-card">
      <div className="flex items-center gap-2 font-medium">
        <KeyRound className="size-4 text-warn" aria-hidden />
        {invalid ? "Token recusado (401)" : "Acesso restrito (401)"}
      </div>
      <p className="mt-1 text-sm text-ink-2">
        {invalid ? "A API não aceitou esse token. Confira o valor de METRICS_TOKEN e tente de novo." : "A fila de revisão usa o mesmo token do /metrics (METRICS_TOKEN)."} O token fica só na memória desta página.
      </p>
      <form onSubmit={submit} className="mt-3 flex flex-wrap items-end gap-2">
        <div>
          <label htmlFor={id} className="text-xs font-semibold text-ink-2">Token</label>
          <input
            id={id}
            type="password"
            autoComplete="off"
            value={value}
            onChange={(event) => setValue(event.target.value)}
            className="mt-1 block w-72 max-w-full rounded-lg border border-line-strong bg-surface px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          />
        </div>
        <button type="submit" className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-on-accent shadow-pop focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          Entrar
        </button>
      </form>
      <RetryButton attempt={attempt} onRetry={onRetry} />
    </div>
  );
}

function Summary({ queue }: { queue: FailureQueue }) {
  const summary = queue.summary;
  if (!summary) return null;
  const rows = summaryRows(summary.by_type);
  const facts = [
    ["Interações", summary.interactions],
    ["Sinalizadas", summary.flagged],
    ["Grupos", summary.groups],
    ["Votos sem linha de chat", summary.votes_without_chat_line],
    ["Linhas ignoradas", summary.lines_skipped],
  ] as const;
  return (
    <Card className="p-5">
      <SectionHeader icon={ListChecks} title="Resumo" />
      <dl aria-label="Totais" className="grid gap-4 sm:grid-cols-3 xl:grid-cols-5">
        {facts.map(([label, value]) => (
          <div key={label}>
            <dt className="text-xs text-ink-2">{label}</dt>
            <dd className="text-2xl font-semibold tracking-tight">{value ?? "—"}</dd>
          </div>
        ))}
      </dl>
      <h3 className="mt-5 text-xs font-semibold text-ink-2">Falhas por tipo</h3>
      {rows.length === 0 ? (
        <p className="mt-1 text-sm text-ink-2">Nenhuma falha sinalizada.</p>
      ) : (
        <ul aria-label="Falhas por tipo" className="mt-2 flex flex-wrap gap-2">
          {rows.map((row) => (
            <li key={row.id} className="flex items-center gap-2 rounded-full border border-line px-3 py-1 text-sm">
              <span>{row.label}</span>
              <Badge tone={typeTone(row.id)}>{row.count}</Badge>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function GroupItem({ group, textIncluded }: { group: FailureGroup; textIncluded?: boolean }) {
  const [open, setOpen] = useState(false);
  const panel = useId();
  const hasQuestion = Boolean(group.question_masked);
  const votes = Object.entries(group.vote_reasons);
  return (
    <li className="rounded-xl border border-line bg-surface p-4 shadow-card">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={typeTone(group.type)}>{typeLabel(group.type)}</Badge>
        <span className="text-sm text-ink-2">{group.count} {group.count === 1 ? "ocorrência" : "ocorrências"}</span>
        <span className="text-sm font-medium">impacto {group.impact}</span>
        {group.also_types.length > 0 && <span className="text-xs text-ink-3">também: {group.also_types.map(typeLabel).join(", ")}</span>}
      </div>
      <p className={`mt-2 text-sm ${hasQuestion ? "" : "text-ink-2 italic"}`}>
        {groupTitle(group)}
        {!hasQuestion && <span className="not-italic text-ink-3"> (assinatura do grupo: {noTextReason(textIncluded)})</span>}
      </p>
      <dl className="mt-3 grid gap-x-6 gap-y-2 text-xs sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <dt className="text-ink-3">Categoria</dt>
          <dd>{group.category ?? "—"}</dd>
        </div>
        <div>
          <dt className="text-ink-3">Status</dt>
          <dd>{group.status ?? "—"}</dd>
        </div>
        <div>
          <dt className="text-ink-3">Motivo</dt>
          <dd>{group.reason ? (REASON_LABEL[group.reason] ?? group.reason) : "—"}</dd>
        </div>
        <div>
          <dt className="text-ink-3">Primeira / última</dt>
          <dd>
            {group.first_ts ? <time dateTime={group.first_ts}>{dateText(group.first_ts)}</time> : "—"} →{" "}
            {group.last_ts ? <time dateTime={group.last_ts}>{dateText(group.last_ts)}</time> : "—"}
          </dd>
        </div>
      </dl>
      {votes.length > 0 && (
        <p className="mt-2 text-xs text-ink-2">
          Motivos dos votos: {votes.map(([reason, count]) => `${VOTE_REASON_TEXT[reason] ?? reason} (${count})`).join(", ")}
        </p>
      )}
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panel}
        onClick={() => setOpen((value) => !value)}
        className="mt-3 inline-flex items-center gap-1 rounded-md text-sm text-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        <ChevronDown className={`size-4 transition ${open ? "rotate-180" : ""}`} aria-hidden />
        Exemplos ({group.examples.length})
      </button>
      <div id={panel}>
        {!open ? null : group.examples.length === 0 ? (
          <p className="mt-2 text-sm text-ink-2">Sem exemplos neste grupo.</p>
        ) : (
          <ul aria-label={`Exemplos do grupo ${group.group_id}`} className="mt-2 space-y-2">
            {group.examples.map((example) => (
              <li key={example.ref} className="rounded-lg border border-line bg-canvas p-3 text-sm">
                <div>{exampleTitle(example, textIncluded)}</div>
                <div className="mt-1 font-mono text-xs text-ink-3">ref {example.ref}</div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </li>
  );
}

function Ready({ queue }: { queue: FailureQueue }) {
  const groups = (queue.groups ?? []).map(withGroupDefaults);
  return (
    <div className="space-y-6">
      {showTextWarning({ text_included: queue.text_included, groups }) && (
        <div role="note" className="flex items-start gap-2 rounded-xl border border-warn/30 bg-warn-soft p-3 text-sm text-warn">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          <span>Texto de perguntas não garantidamente anonimizado: o mascaramento não cobre nomes próprios nem endereços. Revise antes de compartilhar fora do time.</span>
        </div>
      )}
      <Summary queue={queue} />
      {groups.length === 0 ? (
        <p role="status" className="text-sm text-ink-2">Nenhum grupo de falha na fila.</p>
      ) : (
        <section aria-labelledby="review-groups-title">
          <h2 id="review-groups-title" className="mb-3 text-sm font-semibold">
            Grupos por impacto <span className="font-normal text-ink-2">({groups.length})</span>
          </h2>
          <ul aria-label="Grupos de falha" className="space-y-3">
            {groups.map((group) => (
              <GroupItem key={group.group_id} group={group} textIncluded={queue.text_included} />
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

export function ReviewView() {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  // The token only lives in this component's memory: never in storage, URL or logs.
  const [token, setToken] = useState<string | undefined>(undefined);
  // Bumped by "Tentar de novo": resending the same token still triggers a new fetch.
  const [attempt, setAttempt] = useState(1);
  const retry = () => setAttempt((value) => value + 1);

  useEffect(() => {
    let active = true;
    setLoad({ state: "loading" });
    api
      .reviewFailures(token)
      .then((result) => {
        if (!active) return;
        if (result.code === 200) setLoad({ state: "ready", data: result.body as FailureQueue });
        else if (result.code === 401) setLoad({ state: "auth", invalid: token !== undefined });
        else if (result.code === 503) {
          setLoad({
            state: "error",
            unavailable: true,
            message: "A API está sem METRICS_TOKEN configurado, então a fila de revisão fica fechada. Defina o token no servidor (ou use APP_ENV=development).",
          });
        } else setLoad({ state: "error", unavailable: false, message: errorMessage(result.body as ErrorBody) });
      })
      .catch(() => active && setLoad({ state: "error", unavailable: false, message: "Não foi possível falar com a API." }));
    return () => {
      active = false;
    };
  }, [token, attempt]);

  return (
    <>
      <PageHeader
        title="Revisão"
        description="Fila de revisão de falhas, ordenada por impacto: injeções bloqueadas, votos 👎, respostas sem fundamento e outras. Lida de um arquivo já anonimizado, sem chamar o LLM."
      />
      {load.state === "loading" && (
        <p role="status" className="flex items-center gap-2 text-sm text-ink-2">
          <ListChecks className="size-4 animate-pulse" aria-hidden /> Carregando a fila de revisão…
        </p>
      )}
      {load.state === "auth" && <TokenForm invalid={load.invalid} attempt={attempt} onSubmit={setToken} onRetry={retry} />}
      {load.state === "error" && (
        <div role="alert" className="rounded-xl border border-line bg-surface p-5 shadow-card">
          <div className="flex items-center gap-2 font-medium">
            <TriangleAlert className="size-4 text-warn" aria-hidden />
            {load.unavailable ? "Revisão indisponível (503)" : "Não foi possível carregar a fila"}
          </div>
          <p className="mt-1 text-sm text-ink-2">{load.message}</p>
          <RetryButton attempt={attempt} onRetry={retry} />
        </div>
      )}
      {load.state === "ready" && !load.data.available && (
        <div role="status" className="rounded-xl border border-line bg-surface p-5 shadow-card">
          <div className="font-medium">Ainda não há fila de revisão</div>
          <p className="mt-1 text-sm text-ink-2">
            O arquivo <code className="font-mono text-xs">reports/failure_queue.json</code> não existe (ou <code className="font-mono text-xs">FAILURE_QUEUE_PATH</code> / <code className="font-mono text-xs">FAILURE_QUEUE_DIR</code> aponta para outro lugar). Gere-o com{" "}
            <code className="font-mono text-xs">uv run python scripts/mine_failures.py --log artifacts/monitoring/interactions.jsonl</code>.
          </p>
        </div>
      )}
      {load.state === "ready" && load.data.available && <Ready queue={load.data} />}
    </>
  );
}
