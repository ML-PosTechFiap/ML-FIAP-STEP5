# Observabilidade do /chat

O pipeline RAG (guardrail de entrada, triagem, retrieval, geração, guardrail de saída) emite três coisas, **sem nunca registrar o texto da pergunta, da resposta ou dados pessoais**:

1. **Métricas Prometheus** em `GET /metrics`.
2. **Logs JSON** com `request_id`.
3. **Log de interações** (JSONL, opcional) que alimenta o job de drift e qualidade com Evidently + MLflow.

## O que nunca sai da requisição

Só números e códigos de vocabulário fixo (status, motivo do guardrail, nome da etapa, tipo de PII). Não há pergunta, resposta, trecho do manual, e-mail, telefone nem hash da pergunta. "Perguntas anonimizadas" foi resolvido como **perguntas reduzidas a descritores numéricos** (nº de caracteres e palavras, proporção de maiúsculas e de símbolos). PII mascarado vira só uma **contagem** e uma lista de tipos (`EMAIL`, `PHONE`...). Mensagens de exceção também não vão para o log (só o tipo).

## 1. Métricas (`GET /metrics`)

Formato texto do Prometheus. O registro é por aplicação, então cada `create_app` começa do zero.

| Métrica | Tipo | Rótulos | Como ler |
|---|---|---|---|
| `copilot_chat_requests_total` | contador | `status` (answered, blocked, out_of_scope, not_found, routed, unavailable, error) | Volume e mistura de desfechos |
| `copilot_chat_refusals_total` | contador | `reason` (código do guardrail, ex. `RETRIEVAL_OUT_OF_SCOPE`, `ANSWER_NOT_FOUND`) | Por que o copiloto recusou ou bloqueou |
| `copilot_prompt_injection_blocks_total` | contador | `source` (`user`, `rag_chunk`), `category` (lista fixa abaixo) | Bloqueios de injeção direta e indireta antes de chamar o LLM |
| `copilot_chat_rate_limited_total` | contador | | Respostas 429 |
| `copilot_chat_pii_masked_total` | contador | `type` | Quantos dados pessoais foram mascarados (só a contagem) |
| `copilot_chat_stage_seconds` | histograma | `stage` (input_guard, triage, retrieval, generation, output_guard) | Latência por etapa. `triage` é extra em relação às quatro pedidas |
| `copilot_chat_request_seconds` | histograma | | Latência total do `/chat` |
| `copilot_chat_retrieved_chunks` | histograma | | Quantos trechos o retrieval devolveu |
| `copilot_chat_evidence_score` | histograma | | Score de evidência (melhor trecho). Queda sustentada indica perguntas fora do manual ou índice defasado |
| `feedback_total` | contador | `vote` (`up`, `down`) | Votos 👍/👎 nas respostas (primeiro voto por `request_id`). Sem rótulo de usuário, pergunta ou motivo |
| `copilot_rag_ready`, `copilot_llm_configured`, `copilot_triage_model_loaded`, `copilot_manual_chunks` | gauge | | Prontidão, atualizada a cada scrape |

Exemplos de consulta (PromQL):

    histogram_quantile(0.95, sum by (le, stage) (rate(copilot_chat_stage_seconds_bucket[5m])))
    sum by (reason) (rate(copilot_chat_refusals_total[1h]))
    sum(rate(copilot_chat_requests_total{status="out_of_scope"}[1h])) / sum(rate(copilot_chat_requests_total[1h]))

    sum(increase(feedback_total{vote="down"}[1d])) / sum(increase(feedback_total[1d]))

### Categorias de prompt injection

`category` aceita somente `ignore_instructions`, `system_prompt_leak`, `jailbreak_persona`, `role_delimiter`, `bypass_guard` e `legacy_pattern` (regras normalizadas anteriores sem categoria específica). `source=user` inclui a pergunta atual e perguntas do histórico; `source=rag_chunk` identifica instruções nos trechos recuperados. As 12 séries começam em zero por aplicação. O contador incrementa uma vez por categoria distinta da primeira decisão que bloqueou a requisição, sem texto, regex, identificador de documento ou request_id nos rótulos. Uma decisão pode corresponder a mais de uma categoria: sua soma não representa o número de requisições bloqueadas; use `copilot_chat_refusals_total` para isso.

A entrada continua retornando HTTP 400 com `INPUT_PROMPT_INJECTION`. Um trecho suspeito interrompe o pipeline sem chamar o LLM, retorna HTTP 200 com `status=blocked`, `RETRIEVAL_PROMPT_INJECTION` e sem fontes; é um problema no contexto recuperado, não um erro de entrada do usuário. Os checks anteriores de entrada e o mascaramento de PII são preservados. O detector é determinístico, roda localmente e não usa chaves pagas. Regras léxicas podem ter falsos positivos e não garantem detectar toda injeção.

**Exposição:** `/metrics` não tem rate limit e não aparece no Swagger. Exponha só na rede interna (scrape do Prometheus/ADOT na VPC), nunca pelo WAF/ALB público.

**Autenticação (`METRICS_TOKEN`).** Com o token definido, `GET /metrics` exige `Authorization: Bearer <token>` (comparação em tempo constante) e responde `401` com `WWW-Authenticate: Bearer` sem ele ou com valor errado. Sem token, `/metrics` responde `503`, sem expor métricas; só `APP_ENV=development` explícito permite scrape anônimo. Ambiente ausente, vazio ou desconhecido fica fechado. `APP_ENV=production` recusa a criação da aplicação sem token. O Compose local usa `development` explicitamente; não publique essa configuração sem token. Só `/metrics` é protegido, e `/health` continua disponível. No Prometheus: `authorization: { credentials_file: ... }` no `scrape_config`. Gere um valor longo e aleatório e guarde-o no gerenciador de segredos, nunca no repositório. Prefira também a rede interna.

## Feedback (`POST /feedback`)

O Copilot (`/demo`) mostra 👍/👎 em cada resposta. O corpo é `{"request_id": "...", "vote": "up"|"down", "reason": "incorrect"|"incomplete"|"not_in_manual"|"off_topic"|"other"}` (`reason` é opcional e só aceita esses códigos). O `request_id` é o cabeçalho `X-Request-ID` da resposta do `/chat`. Campos extras, texto livre e ids fora do padrão `[A-Za-z0-9._-]{1,64}` dão `422`.

- **Idempotente por `request_id`.** O primeiro voto conta (`{"status":"recorded"}`); repetir, ou mudar o voto, devolve `{"status":"duplicate"}` e não altera nada. Um id que o `/chat` nunca respondeu (ou removido pela retenção) devolve `{"status":"ignored"}` com `200` e não conta. A API mantém os últimos 5 000 ids em SQLite (`FEEDBACK_DB_PATH`, padrão `data/feedback.sqlite3`), com categoria, scores, voto e motivo fixo, sem texto. O Compose monta o volume durável `feedback`; reinícios preservam IDs e votos. Todos os workers no mesmo host devem usar o mesmo arquivo em volume local persistente. `BEGIN IMMEDIATE` serializa gravações entre processos; cada operação confirma ou desfaz a transação e fecha a conexão. Falhas de armazenamento não causam fallback para memória. Um `/chat` repetindo um id existente não sobrescreve metadados nem libera outro voto.
- **Limite de topologia:** SQLite não atende réplicas com volumes independentes ou hosts distintos. Não colocar esse arquivo em NFS. Antes de escalar entre hosts, aprovar e implementar um banco compartilhado. Não apagar o volume nas atualizações; incluir o arquivo no backup e restringir o acesso ao diretório ao usuário da API.
- **Métricas e log:** `feedback_total` e JSONL continuam por processo. Não há transação única entre SQLite, Prometheus e JSONL: um crash depois de confirmar o voto pode perder o incremento ou a linha, sem permitir votar novamente. O SQLite é a fonte durável dos votos; os contadores Prometheus zeram no reinício.
- **Rate limit:** o `/feedback` **divide o contador do `/chat`** (mesmo limite por minuto e por IP): votos e perguntas do mesmo IP somam na mesma janela e um voto também pode receber `429`.
- **Log de interações:** se `INTERACTION_LOG_PATH` estiver ligado, cada voto vira uma linha com `ts`, `request_id`, `feedback_vote`, `feedback_reason`, `category` (intenção), `best_score` e `evidence_score`; os demais campos ficam `null`. O job de drift ignora essas linhas.

## 2. Logs estruturados

Cada linha é um JSON com `ts`, `level`, `logger`, `request_id`, `message` e campos extras. A requisição `chat_request` traz `status`, `reason`, `category`, `chunks`, `evidence_score`, `pii_count`, `total_ms` e `stage_ms`.

Nos bloqueios de injeção, `chat_request` acrescenta `injection_source` e `injection_categories`, com os mesmos códigos fixos das métricas. Metadados desconhecidos são descartados, nunca convertidos em texto livre. O JSONL opcional mantém seu contrato e registra o motivo fixo do bloqueio, sem adicionar o conteúdo detectado.

- `request_id`: vem do cabeçalho `X-Request-ID` se casar com `[A-Za-z0-9._-]{1,64}` e não contiver PII ou token secreto reconhecido pelos scanners; senão a API gera um uuid4. É devolvido no mesmo cabeçalho da resposta, então dá para correlacionar um chamado do usuário com a linha de log. Use identificadores opacos, nunca nomes, documentos ou credenciais.
- Nível: `LOG_LEVEL` (padrão `INFO`).

## 3. Log de interações e job de drift/qualidade

O log fica **desligado por padrão**. Para ligar:

    INTERACTION_LOG_PATH=artifacts/monitoring/interactions.jsonl uv run uvicorn api.main:app

Cada linha (arquivo com permissão 0600) tem: `ts`, `request_id`, `status`, `reason`, `category`, `confidence`, `to_rag`, `routing_reason`, `best_score`, `evidence_score`, `chunks`, `pii_count`, `pii_types`, `char_count`, `word_count`, `uppercase_ratio`, `symbol_ratio`, `total_ms`, `stage_ms`, `llm`, `feedback_vote`, `feedback_reason` (os dois últimos só nas linhas de voto). Qualquer outra chave é descartada na escrita e na leitura. Falha de escrita nunca derruba o `/chat`.

Rodar o job (precisa do grupo `monitoring`, que não vai nas imagens Docker; rode local ou no CI):

    uv sync --group monitoring
    uv run python scripts/monitor_interactions.py --log artifacts/monitoring/interactions.jsonl

| Opção | Padrão | Função |
|---|---|---|
| `--log` | | Log atual (obrigatório) |
| `--reference-log` | | Log de referência. Sem ele, divide o log por tempo |
| `--reference-fraction` | 0.5 | Fração mais antiga usada como referência |
| `--min-rows` | 20 | Mínimo de interações para o relatório fazer sentido |
| `--out-dir` | `artifacts/monitoring` | Saída |
| `--no-mlflow` | | Não registra no MLflow |

Saídas: `interactions_report.html` (Evidently), `interactions_summary.json` e uma execução no MLflow, experimento **`interaction-monitoring`**, com parâmetros, métricas e os dois arquivos como artefatos. Os dois arquivos ficam em `artifacts/monitoring/` (ignorado pelo git).

**Como ler.** O Evidently compara referência × atual coluna a coluna (K-S para numéricas, teste z para categóricas, p < 0,05). O dataset entra em drift quando pelo menos 50% das colunas derivam. Colunas com menos de 5 valores são puladas e listadas em `skipped_columns`. No MLflow:

- `dataset_drift`, `drift_share`, `drifted_columns`: o veredito geral.
- `drifted_<coluna>` e `score_<coluna>`: qual coluna mudou.
- `reference_*` e `current_*`: taxas de recusa, bloqueio, fora de escopo, "não encontrado", roteamento, resposta e PII, mais p50/p95 de latência, evidência e confiança.

Sinais típicos: `evidence_score` caindo e `refusal_rate` subindo (perguntas fora do manual ou índice desatualizado); `char_count` mudando (canal novo ou truncamento); `ms_generation` subindo (provedor do LLM lento).

**Limites.** O job usa só descritores numéricos, então não detecta mudança de *assunto* das perguntas; para isso é preciso avaliar com o conjunto rotulado (`scripts/evaluate_rag.py`). Os testes usam dados sintéticos com semente fixa; ainda não há tráfego real para calibrar limiares.

## Testes

`tests/unit/test_observability.py`, `tests/unit/test_interaction_monitoring.py`, `tests/api/test_observability.py`, `tests/api/test_feedback.py`, `tests/api/test_feedback_persistent.py`, `tests/unit/test_feedback_persistence.py`: reinício da API, voto em processos independentes, retenção, fechamento de conexões, rollback e bloqueio de métricas por padrão; votos, idempotência, `METRICS_TOKEN`, métricas por desfecho, ausência de texto e PII em `/metrics`, logs e arquivos, `request_id`, 429/503, o log de interações e o job (drift detectado, controle sem drift, execução no MLflow).
