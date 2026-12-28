# Consolidação da Entrega da Pós-Graduação (MLOps & GenAI)

Este documento consolida a arquitetura, os guardrails, o pipeline de dados, a avaliação honesta offline (`previous.json` e drift) e a observabilidade (`/metrics` protegido) do projeto.

## 1. Arquitetura e Guardrails

- **API FastAPI** ([`src/`](../src/)): expõe `/chat`, `/feedback`, `/demo/quality`, `/health` e `/metrics`.
- **Guardrails de entrada e saída** ([`src/guardrails/`](../src/guardrails/)): detecção/mascaramento de PII sem registrar texto bruto, detector offline de prompt injection/jailbreak ([`src/guardrails/injection_detector.py`](../src/guardrails/injection_detector.py)), bloqueio de domínio vizinho ([`src/guardrails/scope.py`](../src/guardrails/scope.py)) e recusa fora de escopo (`RETRIEVAL_OUT_OF_SCOPE`, `ANSWER_NOT_FOUND`).
- **Pipeline RAG offline** ([`src/rag/`](../src/rag/)): indexação do manual, expansão de consulta com sinônimos ([`src/rag/evidence.py`](../src/rag/evidence.py)) e reescrita de follow-up ([`src/rag/followup.py`](../src/rag/followup.py), contrato em [`docs/followup-contract.md`](followup-contract.md)).

## 2. Pipeline de Dados e Deduplicação

- **Dataset e splits** ([`docs/dataset.md`](dataset.md)): separação estrita entre `dev`, `holdout90` ([`data/eval/holdout90.json`](../data/eval/holdout90.json)) e `holdout_v2` (cego, nunca usado para calibração).
- **Deduplicação por grupo** ([`src/ml/training/dedup.py`](../src/ml/training/dedup.py)): evita vazamento entre treino/referência e teste/produção.
- **Amostragem de drift sem vazamento** ([`src/monitoring/drift/sampling.py`](../src/monitoring/drift/sampling.py)): `grouped_test_split` reutiliza `grouped_holdout` quando `groups` é informado.

## 3. Avaliação Honesta Offline, `previous.json` e Drift

- **Relatório de qualidade RAG** ([`src/rag/quality_report.py`](../src/rag/quality_report.py)):
  - Gera `artifacts/quality/report.json`, `report.md` e `previous.json`.
  - Antes de gravar um novo `report.json`, valida o relatório atual e o copia atomicamente para `previous.json` (`atomic_write`), garantindo que `GET /demo/quality` nunca leia um arquivo pela metade.
  - Na primeira execução, `previous.json` não existe (`previous: null` na API).
- **Relatório do classificador** ([`src/ml/training/classifier_report.py`](../src/ml/training/classifier_report.py)):
  - Segue o mesmo padrão de rotação atômica entre `classifier.json` e `classifier_previous.json`.
- **Experimento de drift** ([`src/monitoring/drift/experiment.py`](../src/monitoring/drift/experiment.py)):
  - `run_experiment` aceita `groups` opcional, repassa para `test_split(data, groups=groups)` e registra `split_mode` (`"grouped"` ou `"random"`) no resultado JSON.

## 4. Observabilidade e `/metrics` Protegido

- Detalhes completos em [`docs/observabilidade.md`](observabilidade.md).
- **`GET /metrics`**: formato Prometheus, sem rate limit e fora do Swagger, para scrape em rede interna.
- **Proteção via `METRICS_TOKEN`**: quando definido, exige `Authorization: Bearer <token>` (comparação em tempo constante) e retorna `401` com `WWW-Authenticate: Bearer` se ausente ou inválido. Sem token, retorna `503`; só `APP_ENV=development` explícito permite acesso anônimo. `APP_ENV=production` exige token na inicialização.
- **Privacidade**: nenhuma pergunta, resposta ou PII bruto sai da requisição; apenas contadores, histogramas e descritores numéricos.

## 5. Testes Automatizados Offline

- Qualidade e `previous.json`: [`src/rag/quality_report.py`](../src/rag/quality_report.py)
- Drift e amostragem agrupada: [`tests/test_drift_sampling.py`](../tests/test_drift_sampling.py), [`tests/test_drift_experiment_dedup.py`](../tests/test_drift_experiment_dedup.py)
- Observabilidade e `/metrics`: [`docs/observabilidade.md`](observabilidade.md)
- Consistência de links da documentação: [`tests/test_docs_links.py`](../tests/test_docs_links.py)
- Model card e data card (gerados de artefatos versionados; `--check` no CI): [`docs/model-card.md`](model-card.md), [`docs/data-card.md`](data-card.md), via `scripts/generate_model_card.py`
- Orçamento de latência por etapa do `/chat` (relógio falso, sem tempo real): [`src/rag/latency_budget.py`](../src/rag/latency_budget.py) e `data/eval/latency_budget.json`

## Revisão de falhas

Fila anônima de falhas (votos 👎, injeção, evidência baixa, latência) e candidatos a cenário: [`docs/revisao-de-falhas.md`](revisao-de-falhas.md).

Re-rotulagem humana e re-treino offline com critério de promoção: [`docs/relabel-retrain.md`](relabel-retrain.md).
