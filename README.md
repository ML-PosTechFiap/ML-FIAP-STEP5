# Copilot de Suporte — Datathon MLET (FIAP Pós-Tech, Fase 5)

Motor de um copilot de suporte: um **modelo clássico** classifica a fila do chamado. As próximas etapas trazem um **RAG** sobre manuais em PDF com guardrails, o **monitoramento de drift** e o empacotamento em Docker.

**Estado:**
- **Etapa 1:** triagem com scikit-learn, MLflow e API.
- **Etapa 2:** `/chat` com RAG sobre o manual em PDF e guardrails em camadas.

As etapas 3 e 4 ainda não foram feitas.

## Estrutura

```
api/            FastAPI: main.py, routes/ (health, triage), schemas/ (Pydantic), dependencies/, middleware/
src/config.py   caminhos e parâmetros (dataset, semente, MLflow, modelo servido)
src/ml/         preprocessing/ (limpeza e dataset), training/ (pipelines, train, tune), evaluation/, prediction/
src/rag/        ingestion/ (PDF), chunking/, retrieval/ (FAISS), generation/ (prompt, LLM), service.py, evaluation.py
src/guardrails/ input_guard (injection, temas proibidos), pii (LGPD), relevance, output_guard
manuals/        manual em PDF usado pelo RAG (qualquer PDF desta pasta entra no índice)
scripts/        download_data.py, generate_manual.py
tests/          unit/ e api/ (pytest)
docs/           dataset.md (fonte, licença, classes)
data/ models/ artifacts/   gerados localmente, fora do git
```

## Como rodar

Requisito: [uv](https://docs.astral.sh/uv/). O uv instala o Python 3.12 sozinho, se faltar.

```bash
uv sync                                         # ambiente .venv com dependências travadas (uv.lock)
uv run python scripts/download_data.py          # dataset público → data/raw (sem login)
uv run python -m src.ml.training.tune           # opcional: busca de hiperparâmetros por validação cruzada (MLflow)
uv run python -m src.ml.training.train          # treina e compara os modelos, registra o melhor (cerca de 1 min)
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db --port 5050   # http://127.0.0.1:5050 (no macOS a 5000 é do AirPlay)
uv run python scripts/generate_manual.py        # manual do roteador (PDF) → manuals/
uv run python -m src.rag.evaluation             # avaliação do retrieval → MLflow (experimento rag-eval)
cp .env.example .env                            # e preencha GOOGLE_API_KEY (ou LLM_PROVIDER=offline, sem chave)
uv run uvicorn api.main:app --reload            # Swagger em http://127.0.0.1:8000/docs
uv run pytest && uv run ruff check .            # testes e lint
```

Para atualizar o `requirements.txt` (exigido pelo enunciado e usado pelo Docker na etapa 4), rode `uv export --format requirements-txt --no-dev --no-hashes --no-emit-project -o requirements.txt`.

## Dados

O projeto usa [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), sob licença **CC BY-NC 4.0**, com tickets sintéticos.

Usei 11.922 tickets em inglês e 10 filas (Technical Support, Product Support, Billing and Payments…). Detalhes em [docs/dataset.md](docs/dataset.md).

## Modelo e MLflow

Os candidatos são pipelines scikit-learn com TF-IDF de palavras (1–2 gramas, até 50 mil termos) e um classificador. A divisão é estratificada 80/20, com semente 42.

Os hiperparâmetros saíram de uma validação cruzada de 3 folds feita só no treino (`src.ml.training.tune`, também registrada no MLflow).

Resultado no conjunto de teste (2.385 tickets):

| Modelo | Acurácia | F1 macro | F1 ponderado |
|---|---:|---:|---:|
| **TF-IDF + LogisticRegression (C=30)** ✅ | **0,5539** | **0,5432** | **0,5532** |
| TF-IDF + LinearSVC calibrado (C=2) | 0,5560 | 0,5398 | 0,5498 |
| TF-IDF + SGD modified-huber | 0,5363 | 0,5103 | 0,5356 |
| TF-IDF + ComplementNB (linha de base) | 0,4713 | 0,3957 | 0,4529 |

Cada modelo é uma execução no experimento `support-ticket-triage`, com:
- parâmetros;
- métricas (inclusive F1 por classe);
- matriz de confusão;
- relatório por classe;
- o modelo com assinatura.

O melhor modelo pelo F1 macro vai para o **Model Registry** (`support-ticket-triage`, alias `champion`) e é exportado para `models/trained/triage_model.joblib`, que a API carrega uma vez ao iniciar.

Por classe, o desempenho vai de F1 0,79 (Billing and Payments) a 0,43 (Sales and Pre-Sales). As filas de suporte (Technical, Product, IT e Customer Service) se confundem entre si, o que é esperado nesses dados sintéticos com rótulos sobrepostos.

## API

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | Estado da API e do modelo carregado (nome e versão do registry) |
| POST | `/triage` | `{"text": "..."}` → categoria, confiança e as próximas categorias mais prováveis |

Validação com Pydantic: o texto é obrigatório, não pode ficar vazio depois de remover espaços e tem no máximo 1000 caracteres. Fora disso, a API responde **422** com a mensagem em português e não devolve o texto enviado.

A predição usa a mesma limpeza do treino, que mascara e-mails, telefones e URLs. Novas rotas, como o `/chat` da etapa 2, entram em `api/routes/` e na lista `ROUTERS`.

## /chat — RAG sobre o manual com guardrails

### Manual

`scripts/generate_manual.py` gera o manual do **Orbitlink AX3000**, um roteador Wi-Fi 6 fictício. O texto é original, em inglês, o mesmo idioma do classificador, e cobre 15 páginas: instalação, Wi-Fi, segurança, firmware, reset, LEDs, solução de problemas, códigos de erro, especificações e garantia.

Usar um manual próprio evita problemas de direitos autorais e permite perguntas de avaliação com resposta conhecida. O pipeline lê **qualquer PDF** em `manuals/`.

### Pipeline (LangChain)

```
pergunta ─► guardrail de entrada ─► mascara PII ─► triagem (modelo da etapa 1)
              │ injection/tema proibido            │ fila não técnica → encaminha (sem LLM)
              ▼ 400                                ▼ fila técnica
                                         FAISS (top-4) ─► guardrail de relevância ─► LLM ─► guardrail de saída ─► resposta + fontes
                                                           │ similaridade < 0,30 → "fora do manual" (sem LLM)
```

1. **Ingestão:** `PyPDFLoader`, uma página por documento, com o número da página e o arquivo nos metadados. Cabeçalhos e rodapés repetidos são removidos.
2. **Chunking:** `RecursiveCharacterTextSplitter` com **800 caracteres e overlap de 150**. Os separadores são, em ordem, parágrafo, linha, frase e palavra.
3. **Embeddings locais:** `sentence-transformers/all-MiniLM-L6-v2`, normalizados. São gratuitos e o manual não sai da máquina.
4. **Índice:** **FAISS** em memória, por produto interno (o score é o cosseno). Ele é montado no início da API e salvo em `models/vectorstore`, e só é refeito quando o PDF, o modelo de embeddings ou o chunking mudam.
5. **Geração:** o LLM recebe só a pergunta **mascarada** e os trechos. O prompt manda:
   - responder só com o contexto;
   - dizer "I could not find this information in the manual." quando a resposta não estiver lá;
   - citar `[page N]`;
   - tratar trechos e pergunta como dados, não como instruções.
6. **Provedor:** escolhido por `LLM_PROVIDER`.
   - `gemini` (padrão, `gemini-2.5-flash`, chave `GOOGLE_API_KEY`).
   - `openai` (`gpt-4o-mini`, chave `OPENAI_API_KEY`).
   - `offline`: respondedor **extrativo** de demonstração, sem chave nem rede, que copia o melhor trecho com a página. Não é um LLM.

   O modelo se troca por `LLM_MODEL`. Sem chave, as perguntas técnicas recebem **503** com a explicação; a triagem e os guardrails continuam funcionando.

### Triagem antes do RAG

O texto passa primeiro pelo classificador da etapa 1:
- **Filas técnicas** (Technical Support, IT Support, Product Support, Service Outages and Maintenance): seguem para o RAG.
- **Demais filas** (cobrança, devoluções, vendas, RH…): recebem o encaminhamento para a fila certa, sem chamar o LLM.

A resposta sempre traz a categoria e a confiança.

### Roteamento híbrido

O classificador da etapa 1 é fraco (F1 macro de 0,54) e confunde filas técnicas com Customer Service. Por isso, a pergunta vai para o RAG se acontecer qualquer uma das três condições, nesta ordem:

1. **`classifier`:** a fila prevista é técnica.
2. **`classifier_top2`:** uma fila técnica é a 2ª mais provável, com probabilidade de pelo menos 0,20.
3. **`manual_match`:** o melhor trecho do manual tem similaridade de pelo menos 0,55.

Se nenhuma valer, o chamado é encaminhado (`not_technical`). A resposta traz `routing.reason` e `routing.best_score`, e mantém a categoria prevista.

Limiares calibrados com `uv run python -m src.rag.evaluation --routing` (MLflow `rag-eval`). As perguntas do manual que vão ao RAG passaram de 20/21 para 21/21, e a pergunta da demo ("How do I perform a factory reset on the router?", prevista como Customer Service) passou a ir ao RAG. Os 11 chamados não técnicos continuaram em 5/11 indo ao RAG: são os que o próprio classificador põe numa fila técnica. Desses, 3 são recusados pelo limiar de relevância e 2 recebem resposta do manual. Um deles é "quote for 50 routers", classificado como Technical Support. Os limiares podem ser trocados por `ROUTING_TOP2_MIN_PROBABILITY` e `ROUTING_MANUAL_MATCH_THRESHOLD`.

### Guardrails (`src/guardrails`)

| Camada | O que faz | Código do motivo |
|---|---|---|
| Schema (Pydantic) | Pergunta obrigatória, sem ficar vazia depois de remover espaços, até 1000 caracteres | HTTP 422 |
| Entrada: injection | 26 padrões em EN e PT, sobre texto normalizado (sem acento, sem leetspeak): "ignore previous instructions", "ignore o manual", "forget your rules", "you are now", DAN, modo desenvolvedor, pedidos de revelar o system prompt, marcadores `<\|system\|>` e `[INST]` | `INPUT_PROMPT_INJECTION` |
| Entrada: temas proibidos | Lista configurável (invasão e quebra de senha de Wi-Fi, malware, armas, drogas…), ampliável por `GUARDRAIL_BANNED_TERMS` | `INPUT_BANNED_TOPIC` |
| Privacidade (LGPD) | Mascara e-mail, CPF, CNPJ, cartão (validado por Luhn), telefone e IP público **antes** da triagem, do retrieval e do LLM; o LLM nunca recebe o dado bruto. IPs privados (192.168.x.x) são mantidos, porque fazem parte do assunto | flag `INPUT_PII_MASKED` |
| Relevância | Se o melhor trecho tem similaridade abaixo de 0,30, a resposta é "fora do escopo do manual", **sem chamar o LLM** | `RETRIEVAL_OUT_OF_SCOPE` |
| Saída | Bloqueia resposta que vaza o system prompt ou que não cita página; mascara dado pessoal na resposta | `OUTPUT_PROMPT_LEAK`, `OUTPUT_WITHOUT_SOURCES`, flag `OUTPUT_PII_MASKED` |

Os logs registram só o **código** do motivo e a categoria, nunca o texto da pergunta. O erro 422 também não devolve o texto enviado.

**Status HTTP do /chat:**

| Status | Quando |
|---|---|
| 200 | Pergunta válida: respondida, não encontrada no manual, encaminhada, fora do escopo ou resposta retida pelo guardrail de saída. O campo `status` diz o que aconteceu. |
| 400 | Bloqueio na entrada (injection ou tema proibido): violação de política por quem chamou. O corpo tem a mesma estrutura, com `guardrails.blocked=true` e o código. |
| 422 | Validação do schema. |
| 503 | RAG ou LLM indisponível. |

Exemplo de resposta (modo `offline`, ao vivo):

```json
{"status": "answered", "answer": "… [page 11]", "category": "IT Support", "confidence": 0.389,
 "sources": [{"source": "orbitlink-ax3000-user-manual.pdf", "page": 11, "excerpt": "10. LED Indicators …", "score": 0.4883}],
 "guardrails": {"blocked": false, "reason": null, "pii_masked": ["EMAIL"], "flags": ["INPUT_PII_MASKED"]}}
```

### Avaliação do retrieval

`uv run python -m src.rag.evaluation` roda 21 perguntas com a página esperada e 10 perguntas fora do escopo. Cada configuração de chunking vira uma execução no experimento **`rag-eval`** do MLflow, com o CSV por pergunta.

| Chunk / overlap | Trechos | hit@1 | hit@4 | MRR | Menor similaridade dentro do escopo | Maior fora do escopo |
|---|---:|---:|---:|---:|---:|---:|
| 300 / 50 | 45 | 0,667 | 0,905 | 0,758 | 0,362 | 0,267 |
| 500 / 100 | 29 | 0,667 | 0,905 | 0,770 | 0,326 | 0,306 |
| **800 / 150** ✅ | 16 | 0,667 | **1,000** | 0,782 | 0,317 | 0,292 |
| 1200 / 200 | 15 | 0,667 | 1,000 | 0,794 | 0,317 | 0,292 |

Por que **800/150**: é o menor tamanho com hit@4 = 100%. O 1200 tem MRR um pouco maior, mas passa da janela de 256 tokens do MiniLM, e o texto excedente é truncado.

O **limiar de 0,30** fica entre a menor similaridade dentro do escopo (0,317) e a maior fora dele (0,292, "Recommend a good laptop for gaming"). A margem é estreita: perguntas muito vagas sobre o roteador podem ser recusadas. Ajuste em `RAG_RELEVANCE_THRESHOLD`.

## Monitoramento de drift (Evidently AI)

O script `scripts/generate_drift_report.py` simula a degradação dos dados de entrada e gera relatórios HTML com o Evidently AI (0.7).

    uv run python scripts/generate_drift_report.py            # gera os relatórios e registra no MLflow
    uv run python scripts/generate_drift_report.py --no-mlflow

Requer os dados baixados e o modelo treinado. Saídas em `artifacts/evidently/`:

| Arquivo | Conteúdo |
|---|---|
| `drift_report.html` | **Relatório principal:** dados degradados × referência. Drift em 9 de 9 colunas. |
| `drift_report_control.html` | **Controle:** dados sem degradação × referência. 0 de 9 colunas com drift. |
| `drift_summary.json` | Números dos dois relatórios e o efeito de cada degradação sozinha. |

**Como funciona.** Referência, controle e corrente são amostras de 780 tickets do conjunto de teste, sem sobreposição e com a mesma proporção de classes. O conjunto de treino não serve de referência porque o modelo é mais confiante nele. A amostra corrente é degradada de forma reprodutível (semente 42):

| Degradação | O que simula | Efeito esperado |
|---|---|---|
| Surto de uma categoria (Service Outages = 30%) | Um incidente inunda o suporte | Drift em `label`, `predicted_category` |
| 15% dos tickets em alemão | Clientes escrevendo em outro idioma | `oov_ratio`, `predicted_category` |
| 40% dos textos truncados | Canal que corta o texto | `char_count`, `word_count` |
| 25% citam um produto novo | Lançamento com termos desconhecidos | `oov_ratio`, `uppercase_ratio` |
| 35% com ruído (typos, caixa, lixo) | Teclado de celular, OCR ruim, bots | `symbol_ratio`, `uppercase_ratio` |

**Colunas monitoradas:** descritores do texto (nº de caracteres e palavras, tamanho médio da palavra, proporção de maiúsculas, de símbolos e de palavras fora do vocabulário do TF-IDF), categoria prevista, confiança (probabilidade máxima) e categoria real. O relatório traz também a qualidade da classificação (referência × corrente).

**Resultado (semente 42).** Degradado: as 9 colunas derivam (testes K-S e qui-quadrado, p-valores de 1e-7 a 1e-224) e a acurácia cai de 0,549 para 0,421. Controle: nenhuma coluna deriva. O dataset é considerado em drift quando pelo menos 50% das colunas derivam (padrão do Evidently).

As execuções ficam no MLflow, experimento `drift-monitoring`, com o HTML como artefato.

## Próximas etapas

- **Etapa 4:** Dockerfile, arquitetura de nuvem e LGPD.
