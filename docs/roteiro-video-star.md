# Roteiro de Vídeo STAR (5 min) — Support Copilot (FIAP Step 5)

**Modo 100% offline** (`LLM_PROVIDER=offline`, sem chaves pagas de LLM).

## 1. Situação (0:00 – 0:45)
- Problema: atendimentos de suporte técnico exigem triagem rápida e respostas fiéis ao manual, sem vazamento de PII, sem alucinações e com observabilidade segura.

## 2. Tarefa (0:45 – 1:30)
- Construir um copiloto reprodutível 100% offline com:
  - Classificação/roteamento e RAG com citações verificáveis (`MRR@5`, `Recall@5`, `groundedness`).
  - Guardrails contra prompt injection, PII e perguntas de domínio vizinho.
  - Observabilidade Prometheus (`/metrics` fail-closed) e feedback persistente em SQLite.

## 3. Ação (1:30 – 3:45)
Executar no terminal (todos offline):

```bash
LLM_PROVIDER=offline uv run ruff check .
LLM_PROVIDER=offline uv run pytest tests/test_rag_rerank.py tests/test_groundedness.py tests/test_regression_gate.py tests/test_injection_adversarial.py -q
```

Mostrar no código:
- Re-ranker offline e citações: `src/rag/retrieval/reranker.py`
- Groundedness e gate de regressão: `src/rag/groundedness.py`, `src/rag/regression_gate.py`
- Guardrails (injection/PII/domínio vizinho): `src/guardrails/injection_detector.py`, `src/guardrails/scope.py`
- Rotação atômica `previous.json`: `src/rag/quality_report.py`

## 4. Resultado (3:45 – 5:00)
- Suíte offline verde sem custo de API.
- Métricas de qualidade (`MRR@5`, `Recall@5`, `groundedness_rate`) rastreáveis entre execuções via `previous.json` e `regression_gate.py`.
- `/metrics` protegido em produção e índice de feedback persistido em SQLite (`PersistentInteractions`).
