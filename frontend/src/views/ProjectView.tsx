import { Activity, Bot, Cloud, Container, Database, FileSearch, Lock, ShieldCheck, Tags, type LucideIcon } from "lucide-react";
import { useRef } from "react";

import { Card } from "../components/ui";
import { d, gsap, useGSAP } from "../lib/motion";

interface Stage {
  step: string;
  title: string;
  icon: LucideIcon;
  weight: string;
  points: string[];
}

// Facts from the README of the repository (results of the committed training and drift runs).
const STAGES: Stage[] = [
  {
    step: "Etapa 1",
    title: "Triagem, API e tracking",
    icon: Tags,
    weight: "20%",
    points: [
      "TF-IDF + LogisticRegression: acurácia 0,554 e F1 macro 0,543 no teste",
      "4 candidatos comparados no MLflow; o melhor vai ao registry como champion",
      "FastAPI com /health, /triage e /chat",
    ],
  },
  {
    step: "Etapa 2",
    title: "RAG e guardrails",
    icon: FileSearch,
    weight: "30%",
    points: [
      "LangChain lê o PDF, chunking 800/150, embeddings locais (MiniLM)",
      "FAISS + BM25 com barreira de evidência; Gemini 2.5 Flash responde citando a página",
      "Bloqueia injection e temas proibidos; mascara dados pessoais na entrada e na saída",
    ],
  },
  {
    step: "Etapa 3",
    title: "Observabilidade e validação",
    icon: Activity,
    weight: "20%",
    points: [
      "Evidently: drift em 9 de 9 colunas no cenário degradado e 0 no controle",
      "Acurácia cai de 0,549 para 0,421 com os dados degradados",
      "Pydantic: texto obrigatório, de 1 a 1000 caracteres (422 sem eco do texto)",
    ],
  },
  {
    step: "Etapa 4",
    title: "Docker, nuvem e governança",
    icon: Container,
    weight: "15% + 15%",
    points: [
      "Dockerfile multi-stage, usuário não-root, sobe sem rede e com disco só leitura",
      "AWS: ALB + WAF, ECS Fargate com autoscaling, S3, Secrets Manager e CloudWatch",
      "LGPD: só texto mascarado chega ao LLM, sem guardar perguntas nem respostas",
    ],
  },
];

const FLOW: { icon: LucideIcon; label: string }[] = [
  { icon: ShieldCheck, label: "Validação" },
  { icon: Lock, label: "Guardrails + LGPD" },
  { icon: Tags, label: "Triagem" },
  { icon: Database, label: "FAISS + BM25" },
  { icon: Bot, label: "LLM" },
  { icon: ShieldCheck, label: "Saída verificada" },
];

export function ProjectView() {
  const root = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      const tl = gsap.timeline();
      tl.from(".flow-node", { opacity: 0, y: 12, scale: 0.9, duration: d(0.45), stagger: d(0.08), ease: "back.out(2)" });
      tl.from(".flow-line", { scaleX: 0, duration: d(0.35), stagger: d(0.08), ease: "power2.out" }, 0.1);
      tl.from(".stage", { opacity: 0, y: 18, duration: d(0.55), stagger: d(0.08), ease: "power3.out" }, 0.3);
    },
    { scope: root },
  );

  return (
    <div ref={root} className="space-y-5">
      <Card className="p-6">
        <div className="text-xs font-medium tracking-wider text-ink-400 uppercase">Datathon MLET · FIAP Pós-Tech · Fase 5</div>
        <h2 className="mt-1 text-2xl font-semibold tracking-tight">
          Plataforma de suporte híbrida: <span className="text-gradient">triagem, RAG e observabilidade</span>
        </h2>
        <div className="mt-6 flex flex-wrap items-center gap-y-4">
          {FLOW.map(({ icon: Icon, label }, index) => (
            <div key={label} className="flex items-center">
              <div className="flow-node flex flex-col items-center gap-2">
                <span className="grid size-12 place-items-center rounded-2xl bg-gradient-to-br from-brand-400/20 via-brand-500/20 to-brand-600/20 ring-1 ring-brand-500/30">
                  <Icon className="size-5 text-brand-400" aria-hidden />
                </span>
                <span className="text-xs text-ink-300">{label}</span>
              </div>
              {index < FLOW.length - 1 && (
                <span aria-hidden className="flow-line mx-3 mb-6 h-px w-8 origin-left bg-gradient-to-r from-brand-400 to-brand-600 md:w-14" />
              )}
            </div>
          ))}
        </div>
      </Card>

      <div className="grid gap-5 md:grid-cols-2">
        {STAGES.map(({ step, title, icon: Icon, weight, points }) => (
          <Card key={step} className="stage p-5">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-3">
                <span className="grid size-10 place-items-center rounded-xl bg-white/5 ring-1 ring-white/10">
                  <Icon className="size-5 text-brand-400" aria-hidden />
                </span>
                <div>
                  <div className="text-xs text-ink-400">{step}</div>
                  <h3 className="font-semibold">{title}</h3>
                </div>
              </div>
              <span className="rounded-full bg-brand-500/15 px-2.5 py-0.5 text-xs font-medium text-brand-400 ring-1 ring-brand-500/30">
                peso {weight}
              </span>
            </div>
            <ul className="mt-4 space-y-2 text-sm text-ink-300">
              {points.map((point) => (
                <li key={point} className="flex gap-2">
                  <span className="mt-2 size-1 shrink-0 rounded-full bg-brand-400" />
                  {point}
                </li>
              ))}
            </ul>
          </Card>
        ))}
      </div>

      <Card className="flex flex-wrap items-center gap-3 p-4 text-sm text-ink-300">
        <Cloud className="size-4 text-brand-400" aria-hidden />
        Detalhes de nuvem e LGPD no README do repositório (seções “Arquitetura de nuvem (AWS)” e “Privacy by Design”).
      </Card>
    </div>
  );
}
