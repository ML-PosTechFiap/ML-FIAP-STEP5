# syntax=docker/dockerfile:1.7
# Copilot de Suporte — imagem da API (alvo padrão "api") e do MLflow UI (alvo "mlflow").
#
#   docker build -t support-copilot .                         # API
#   docker build --target mlflow -t support-copilot-mlflow .  # MLflow UI com as execuções do treino do build
#
# Estratégia: o build parte de um clone limpo e é reprodutível. Ele instala as dependências travadas (uv.lock, torch
# CPU-only no Linux), baixa o dataset público, treina o modelo (semente fixa), gera o índice FAISS do manual e baixa
# o modelo de embeddings. A API sobe pronta e roda sem rede para modelos (HF offline). A rede só é usada no build.

# Atualizar os digests após revisar os avisos de segurança da tag correspondente.
# python:3.12-slim-trixie (multi-arch OCI index)
ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# ghcr.io/astral-sh/uv:0.12.23
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.23@sha256:61d393e44e249f2e4b526b6c7ddcecce245946826e608e11c93ad4f5bba55b21
# node:24-alpine (multi-arch OCI index); only builds the /demo page, nothing from it reaches the final image but dist/
ARG NODE_IMAGE=node:24-alpine@sha256:c20202e30389495313c0525dea9595a486ff2b09dda6bdf40bf95706e2498a54

FROM ${UV_IMAGE} AS uv

# 0) Página de apresentação (/demo): React + Vite, lock do npm. A imagem da API leva só o build estático.
FROM ${NODE_IMAGE} AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# 1) Dependências (só pyproject + uv.lock: o cache de camada sobrevive a mudanças de código).
#    deps-api: só o runtime da API (grupo principal do pyproject). deps-ml: + grupo "ml" (MLflow, treino, manual).
#    Evidently (grupo "monitoring") e ferramentas de dev não entram em nenhuma imagem.
# O digest fixa a origem; o upgrade aplica correções publicadas no Debian depois da imagem-base.
FROM ${PYTHON_IMAGE} AS os-base
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

FROM os-base AS uv-base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

FROM uv-base AS deps-api
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-default-groups --no-install-project

FROM uv-base AS deps-ml
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-default-groups --group ml --no-install-project

# Só o MLflow (UI), para a imagem do alvo "mlflow": sem torch, sem a API.
FROM uv-base AS deps-mlflow-ui
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-default-groups --only-group ml --no-install-project

# 2) Artefatos: dataset → treino (MLflow) → manual → índice FAISS + modelo de embeddings no cache do Hugging Face.
FROM deps-ml AS artifacts
ENV PATH=/app/.venv/bin:$PATH \
    HF_HOME=/app/.cache/huggingface \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONUNBUFFERED=1
# Só o que o treino lê: assim mudar frontend, api, docs ou testes não invalida a camada de treino (~20 min a frio).
COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY manuals ./manuals
COPY data ./data
RUN python scripts/prepare_artifacts.py \
    && rm -rf data/raw/* data/processed/* "$HF_HOME/hub/datasets--"* \
    && python -c "import json; print(json.load(open('models/trained/triage_model.json'))['metrics'])"

# 3) Base de execução: usuário sem privilégios, sem ferramentas de build (uv fica fora das imagens finais).
FROM os-base AS base
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_DISABLE_AGENT_HINT=1
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
WORKDIR /app

# MLflow UI (docker compose): só o MLflow e o banco do treino feito no build. O SQLite precisa de escrita.
FROM base AS mlflow
COPY --from=deps-mlflow-ui /app/.venv /app/.venv
COPY --from=artifacts --chown=app:app /app/artifacts/mlflow ./artifacts/mlflow
USER 10001:10001
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"]
CMD ["mlflow", "ui", "--backend-store-uri", "sqlite:////app/artifacts/mlflow/mlflow.db", "--host", "0.0.0.0", "--port", "5000"]

# API (alvo padrão). Segredos só no runtime: -e GOOGLE_API_KEY=... (nunca há .env na imagem).
FROM base AS api
ENV FEEDBACK_DB_PATH=/var/lib/copilot/feedback.sqlite3
RUN install -d -m 0700 -o app -g app /var/lib/copilot
ENV HF_HOME=/app/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    LLM_PROVIDER=gemini
COPY --from=deps-api /app/.venv /app/.venv
COPY pyproject.toml ./
COPY api ./api
COPY src ./src
COPY manuals ./manuals
# Drift reports committed to git (scripts/generate_drift_report.py), shown by the /demo page
COPY artifacts/evidently/drift_summary.json artifacts/evidently/drift_report.html artifacts/evidently/drift_report_control.html ./artifacts/evidently/
COPY --from=artifacts /app/models ./models
# Classifier report written by the training at build time (the "Classificador" block of /demo)
COPY --from=artifacts /app/artifacts/quality/classifier.json ./artifacts/quality/classifier.json
COPY --from=artifacts /app/.cache/huggingface ./.cache/huggingface
COPY --from=frontend /frontend/dist ./frontend/dist

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
