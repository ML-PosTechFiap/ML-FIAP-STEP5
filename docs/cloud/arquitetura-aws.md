# Arquitetura de nuvem — AWS

Diagrama: [docs/diagrams/arquitetura-aws.md](../diagrams/arquitetura-aws.md).

## Por que AWS e por que ECS Fargate

- A API é um container stateless de inferência: ela carrega o modelo, o índice e o modelo de embeddings uma vez e responde por HTTP. O **ECS Fargate** roda esse container sem servidores para administrar, com autoscaling por métrica e integração nativa com ALB, Secrets Manager, CloudWatch e IAM.
- **Alternativas equivalentes:**
  - AWS App Runner: mais simples, com menos controle de rede e de escala.
  - Google Cloud Run: escala a zero e combina bem com o Gemini.
  - Azure Container Apps.

  A imagem é a mesma em todas, porque o Dockerfile não depende de nuvem.
- **Por que não Lambda:** o modelo de embeddings, o torch e o FAISS passam de 1 GB descompactados, e a inicialização leva cerca de 15 s. Como container de longa duração, esse custo é pago uma vez por tarefa, não por requisição.
- **Por que não Kubernetes (EKS):** para um serviço, o custo operacional não se justifica. Se a plataforma crescer (vários modelos, GPU, filas), o mesmo container migra para EKS.

## Componentes

| Camada | Serviço | Papel |
|---|---|---|
| Entrada | Route 53 + ACM + **ALB** + AWS WAF | TLS, roteamento para as tarefas saudáveis (health check em `/health`), regras de WAF (limite de taxa por IP, corpo máximo) |
| Computação | **ECS Fargate** (serviço `support-copilot-api`) | Tarefas em sub-redes privadas de 2 zonas de disponibilidade, mínimo de 2 tarefas para alta disponibilidade |
| Imagem | **Amazon ECR** | Imagens versionadas pelo hash do commit, com scan de vulnerabilidades no push |
| Segredos | **Secrets Manager** | `GOOGLE_API_KEY`/`OPENAI_API_KEY`, injetadas como variável de ambiente no início da tarefa; rotação sem rebuild |
| Artefatos | **S3** (versionado, criptografado com KMS) | Modelo treinado, índice FAISS, manuais em PDF, artefatos do MLflow, relatórios do Evidently |
| Experimentos | **MLflow** em Fargate, com backend **RDS PostgreSQL** e artefatos no S3 | Substitui o SQLite local; Model Registry com o alias `champion` |
| Observabilidade | **CloudWatch** (logs, métricas, alarmes) + X-Ray opcional | Logs em JSON só com códigos (status, motivo do guardrail, categoria); métricas de latência, 5xx, taxa de bloqueio e de `out_of_scope` |
| Drift | **EventBridge** (agendamento) + tarefa ECS | Roda `scripts/generate_drift_report.py` sobre a amostra de produção da semana e publica o HTML no S3; alarme se houver drift |
| CI/CD | **GitHub Actions** (OIDC, sem chaves fixas) → ECR → deploy ECS | Ruff, pytest, build, smoke test, push e deploy rolling (ou blue/green com CodeDeploy) |

## Como escala

- **Horizontal, por tarefas.** O ECS Service Auto Scaling usa dois alvos:
  - CPU média de ~60% (o retrieval e a triagem usam CPU);
  - `ALBRequestCountPerTarget`.

  Um alarme de p95 de latência acima de ~3 s também dispara aumento. Começa com mínimo de 2 e máximo de 10 tarefas, a ajustar com teste de carga.
- **Dimensionamento da tarefa:** começar com 1 vCPU e 2–3 GB de memória. O processo carrega o modelo de embeddings, o torch CPU, o FAISS e o classificador. Cada tarefa é independente, porque o índice é somente leitura.
- **Arranque rápido:**
  - **Hoje:** o índice e o modelo de embeddings vão dentro da imagem, prontos no build.
  - **Na nuvem:** o pipeline pode publicar modelo e índice no S3 com versão, e a tarefa baixa no início. Isso permite atualizar o manual sem rebuild.
  - A `startPeriod` do health check do ALB precisa cobrir os ~15–20 s de carga.
- **O gargalo real é o LLM externo:**
  - limitar a concorrência por tarefa;
  - usar timeout e retries (já em `src/rag/generation/llm.py`: timeout 30 s, 2 retries);
  - monitorar as cotas do provedor;
  - perguntas não técnicas e fora do escopo não chamam o LLM, o que já reduz o volume.
- **Muitos manuais:** o FAISS em memória atende bem dezenas de PDFs. Com milhares de documentos ou atualização contínua, trocar por um banco vetorial gerenciado, como OpenSearch Serverless (vector) ou Aurora PostgreSQL com pgvector, mantendo a interface do LangChain.

## Segurança

- **Rede:** tarefas em sub-redes privadas. A saída para a API do LLM passa por NAT Gateway ou, se o provedor oferecer, por endpoint privado. Os Security Groups liberam só ALB → tarefas na porta 8000.
- **Container:**
  - usuário não-root (UID 10001);
  - imagem sem ferramentas de build;
  - sem `.env` dentro;
  - `readonlyRootFilesystem` possível, porque a API não grava em disco.
- **IAM com mínimo privilégio:** a role da tarefa lê só o segredo da chave do LLM e o prefixo do S3 dos artefatos.
- **Dados:**
  - criptografia em trânsito (TLS) e em repouso (KMS no S3, RDS e CloudWatch Logs);
  - retenção de logs definida (veja [docs/lgpd](../lgpd/privacy-by-design.md)).

## Custo (ordem de grandeza, sem preços exatos)

Os itens que mais pesam, do maior para o menor, num volume de demonstração ou piloto:

1. **Chamadas ao LLM:** cobradas por token. Dominam o custo se o volume crescer. O roteamento e a recusa por relevância evitam chamadas desnecessárias.
2. **Fargate:** pago por vCPU-hora e GB-hora. Duas tarefas pequenas ligadas 24/7 são o piso fixo.
3. **ALB e NAT Gateway:** valor fixo por hora mais tráfego.
4. **RDS do MLflow:** uma instância pequena; pode ser desligada fora do horário de treino.
5. **S3, ECR, Secrets Manager e CloudWatch:** pequenos neste volume. A retenção de logs controla o custo do CloudWatch.

Para estimar valores, use a AWS Pricing Calculator com o volume esperado de requisições e de tokens. Os preços mudam por região e ao longo do tempo, por isso não estão fixados aqui.

## Do repositório para a nuvem

1. O CI (`.github/workflows/ci.yml`) roda ruff, pytest, o build da imagem e um smoke test offline. No deploy, ele também:
   - faz login no ECR por OIDC;
   - publica a imagem com a tag do commit;
   - registra uma nova task definition e atualiza o serviço ECS em modo rolling.
2. As variáveis de ambiente da task definition são:
   - `LLM_PROVIDER=gemini`;
   - `LLM_MODEL` (opcional);
   - `GOOGLE_API_KEY`, vinda do Secrets Manager;
   - os limiares `RAG_*` e `ROUTING_*`, se for preciso ajustar.
3. O retreino e a reindexação rodam como tarefas ECS agendadas ou manuais. Elas usam `scripts/prepare_artifacts.py`, registram no MLflow (RDS/S3), promovem o alias `champion` e publicam modelo e índice no S3.
