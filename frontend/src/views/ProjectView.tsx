import { ChevronRight, Cloud, Eye, Route, ShieldCheck, type LucideIcon } from "lucide-react";

import { Card, IconCircle, Label, PageHeader } from "../components/ui";

interface Stage {
  step: string;
  title: string;
  weight: string;
  points: string[];
}

// Facts from the README of the repository (results of the committed training and drift runs).
const STAGES: Stage[] = [
  {
    step: "Etapa 1",
    title: "Triagem, API e tracking",
    weight: "20%",
    points: [
      "TF-IDF + LogReg: F1 macro 0,281 [0,254–0,309] em divisão sem quase duplicatas (o 0,666 anterior era inflado por vazamento)",
      "7 candidatos comparados no MLflow, com validação cruzada e calibração; o melhor vai ao registry como champion",
      "FastAPI com /health, /triage e /chat",
    ],
  },
  {
    step: "Etapa 2",
    title: "RAG e guardrails",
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
    weight: "20%",
    points: [
      "Evidently: drift em 9 de 9 colunas no cenário degradado e 0 no controle",
      "A acurácia cai de 0,549 para 0,421 com os dados degradados",
      "Pydantic: texto obrigatório, de 1 a 1000 caracteres (422 sem eco do texto)",
    ],
  },
  {
    step: "Etapa 4",
    title: "Docker, nuvem e governança",
    weight: "15% + 15%",
    points: [
      "Dockerfile multi-stage, usuário não-root, sobe sem rede e com disco só leitura",
      "AWS: ALB + WAF, ECS Fargate com autoscaling, S3, Secrets Manager e CloudWatch",
      "LGPD: só texto mascarado chega ao LLM, sem guardar perguntas nem respostas",
    ],
  },
];

const ICON: Record<string, LucideIcon> = { "Etapa 1": Route, "Etapa 2": ShieldCheck, "Etapa 3": Eye, "Etapa 4": Cloud };

const FLOW = ["Validação", "Guardrails e LGPD", "Triagem", "Busca no manual", "LLM", "Verificação da saída"];

export function ProjectView() {
  return (
    <>
      <PageHeader
        title="Projeto"
        description="Datathon MLET · FIAP Pós-Tech, Fase 5: plataforma de suporte híbrida com triagem, RAG e observabilidade."
      />
      <Card className="mb-6 p-5">
        <Label>Caminho de um chamado</Label>
        <ol className="mt-3 flex flex-wrap items-center gap-y-2 text-sm">
          {FLOW.map((item, index) => (
            <li key={item} className="flex items-center">
              <span className="rounded-full border border-line bg-canvas px-3 py-1 text-ink">
                <span className="mr-1.5 text-ink-3">{index + 1}</span>
                {item}
              </span>
              {index < FLOW.length - 1 && <ChevronRight className="mx-1 size-4 text-ink-3" aria-hidden />}
            </li>
          ))}
        </ol>
      </Card>
      <div className="grid gap-6 md:grid-cols-2">
        {STAGES.map(({ step, title, weight, points }) => (
          <Card key={step} className="p-5">
            <div className="flex items-center justify-between gap-3">
              <IconCircle icon={ICON[step]} />
              <span className="rounded-full bg-accent-soft px-2.5 py-0.5 text-xs font-medium text-accent">peso {weight}</span>
            </div>
            <div className="mt-4 text-xs text-ink-3">{step}</div>
            <h2 className="mt-0.5 text-base font-semibold">{title}</h2>
            <ul className="mt-3 space-y-2 text-sm leading-6 text-ink-2">
              {points.map((point) => (
                <li key={point} className="flex gap-2">
                  <span className="mt-2.5 size-1 shrink-0 rounded-full bg-accent" />
                  {point}
                </li>
              ))}
            </ul>
          </Card>
        ))}
      </div>
      <p className="mt-6 text-sm text-ink-3">Nuvem e LGPD em detalhe: README do repositório, seções “Arquitetura de nuvem (AWS)” e “Privacy by Design”.</p>
    </>
  );
}
