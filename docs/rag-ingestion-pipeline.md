# Pipeline de Ingestão e Versionamento RAG

Este documento descreve o pipeline versionado, validado, idempotente e atômico de ingestão de manuais PDF para o índice FAISS/BM25 do Support Copilot.

## Componentes

1. **Manifesto e Versionamento (`src/rag/ingestion/manifest.py`)**
   - Gera `index_manifest.json` junto ao índice em `models/vectorstore/`.
   - Registra SHA-256 de cada PDF em `manuals/`, `embedding_model`, `chunk_size`, `chunk_overlap`, `document_count`, `page_count`, `chunk_count` e estatísticas de tamanho (`min`, `mean`, `max` em caracteres).
   - Calcula `manifest_hash` determinístico de 16 caracteres sobre os hashes dos PDFs e parâmetros.

2. **Validação de Qualidade (`src/rag/ingestion/validator.py`)**
   - `validate_pdf`: rejeita arquivos ausentes, vazios (`0` bytes), corrompidos ou sem texto extraível (`IngestionValidationError`).
   - `validate_chunks`: rejeita lista vazia, chunks em branco ou abaixo do tamanho mínimo (`min_length=20`).
   - `validate_index_sanity`: executa uma query de sanidade pós-indexação antes de publicar o índice.

3. **Atualização Idempotente e Atômica (`src/rag/ingestion/pipeline.py` e `scripts/prepare_artifacts.py`)**
   - Compara o `index_manifest.json` existente com os PDFs e parâmetros atuais; se idênticos e `force=False`, pula a reconstrução (`skipped=True`).
   - Ao reconstruir (ou com `--force`), grava o novo índice e manifesto em diretório de *staging* e realiza *swap* atômico (`os.replace`), preservando o índice anterior intacto em caso de falha.

4. **Observabilidade (`api/routes/health.py`)**
   - O endpoint `GET /health` expõe `index_manifest_hash`, `index_documents` e `manual_chunks`, sem expor caminhos internos do sistema de arquivos.

## Execução e Testes Offline

```bash
# Preparar artefatos (pula se manifesto inalterado)
uv run python scripts/prepare_artifacts.py

# Forçar reconstrução
uv run python scripts/prepare_artifacts.py --force

# Testes unitários offline
LLM_PROVIDER=offline uv run pytest tests/unit/test_rag_ingestion_pipeline.py -v
```
