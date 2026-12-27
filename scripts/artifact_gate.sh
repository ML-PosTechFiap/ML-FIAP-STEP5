#!/usr/bin/env bash
# Gate offline de artefatos (roda no CI, junto do e2e_gate.sh que precisa do cache de embeddings):
#   1. model card e data card commitados == gerados dos artefatos versionados;
#   2. orçamento de latência por etapa do /chat (relógio falso, sem rede, sem chave de LLM).
set -euo pipefail
cd "$(dirname "$0")/.."
export LLM_PROVIDER=offline MLFLOW_DISABLE_AGENT_HINT=1
uv run --frozen python scripts/generate_model_card.py --check
uv run --frozen python -m src.rag.latency_budget --check > /dev/null
echo "artifact gate: ok"
