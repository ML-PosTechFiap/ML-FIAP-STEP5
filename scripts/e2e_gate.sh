#!/usr/bin/env bash
# Gate offline do copilot: roda a avaliação ponta a ponta (src.rag.e2e_eval) e sai com 1 se o gate falhar
# (aprovação geral < --min-pass ou falha/n=0 em categoria de segurança). Sem rede e sem chave de LLM, mas precisa do
# modelo de embeddings em cache local (por isso não roda no CI, que não tem o cache). Uso: scripts/e2e_gate.sh [args do e2e_eval]
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
exec uv run --frozen python -m src.rag.e2e_eval "$@"
