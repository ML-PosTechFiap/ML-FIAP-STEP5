# Copilot de Suporte — Datathon MLET (FIAP Pós-Tech, Fase 5)

Motor de um copilot de suporte. Um chamado técnico chega à API e passa por estas etapas:
1. Um **modelo clássico** classifica a fila.
2. Um **RAG** sobre o manual em PDF responde as dúvidas técnicas, sempre atrás de **guardrails** de segurança e privacidade.
3. Um relatório do **Evidently** mostra quando os dados de entrada sofrem drift.

Tudo roda em **Docker** e foi desenhado para escalar na nuvem com proteção de dados (LGPD).

| Etapa | Entrega | Onde |
|---|---|---|
| 1 — Triagem, API e tracking | TF-IDF + LogisticRegression (campeão pelo critério sem vazamento), MLflow local, FastAPI `/triage` | [Modelo e MLflow](#modelo-e-mlflow), [API](#api) |
| 2 — RAG e guardrails | `/chat` com LangChain, FAISS, Gemini e guardrails em camadas | [/chat](#chat--rag-sobre-o-manual-com-guardrails) |
| 3 — Observabilidade e drift | Relatório HTML do Evidently e validação Pydantic | [Drift](#monitoramento-de-drift-evidently-ai) |
| 4 — Docker, nuvem e governança | Dockerfile, compose, CI, arquitetura AWS e LGPD | [Docker](#docker), [Nuvem](#arquitetura-de-nuvem-aws), [LGPD](#privacy-by-design-lgpd) |

## Estrutura

```
api/            FastAPI: main.py, routes/ (health, triage, chat, demo), schemas/ (Pydantic), dependencies/, middleware/
frontend/       página de apresentação /demo: React + Vite + Tailwind + GSAP (src/views, src/components, src/lib)
src/config.py   caminhos e parâmetros (dataset, semente, MLflow, modelo servido)
src/ml/         preprocessing/ (limpeza e dataset), training/ (pipelines, train, tune), relabel/ (rótulos humanos e re-treino), evaluation/, prediction/
src/rag/        ingestion/ (PDF), chunking/, retrieval/ (FAISS + BM25 híbrido), generation/ (prompt, LLM, respondedor extrativo), evidence.py, text_units.py, service.py, evaluation.py
src/guardrails/ input_guard (injection, temas proibidos), pii (LGPD), relevance, output_guard
src/monitoring/ drift/ (degradação, descritores, amostragem) e reports/ (Evidently, MLflow)
manuals/        manual em PDF usado pelo RAG (qualquer PDF desta pasta entra no índice)
scripts/        download_data, generate_manual, prepare_artifacts, generate_drift_report, export_requirements.sh
tests/          unit/ e api/ (pytest, sem rede e sem chave)
docs/           dataset.md, cloud/ (arquitetura AWS), diagrams/ (mermaid), lgpd/ (privacy by design)
Dockerfile, docker-compose.yml, .dockerignore, .github/workflows/ci.yml
data/ models/ artifacts/mlflow   gerados localmente, fora do git
```

## Como rodar

### Com Docker (recomendado para a demonstração)

Requisito: Docker. O build baixa o dataset, treina o modelo, gera o índice e baixa o modelo de embeddings, por isso leva uns 3–5 minutos na primeira vez.

```bash
docker compose up --build                       # API + MLflow UI
#   Demo:      http://localhost:8000/demo       (página de apresentação; http://localhost:8000 redireciona para ela)
#   Swagger:   http://localhost:8000/docs
#   MLflow UI: http://localhost:5050            (execuções do treino feito no build, registry "champion")

# Só a API, com Gemini (a chave vai só como variável de ambiente; nunca há .env na imagem):
docker build -t support-copilot .
docker run --rm -p 8000:8000 -e GOOGLE_API_KEY="$GOOGLE_API_KEY" support-copilot
# Sem chave: -e LLM_PROVIDER=offline (respondedor extrativo de demonstração)
```

O compose lê `LLM_PROVIDER`, `LLM_MODEL`, `GOOGLE_API_KEY`, `OPENAI_API_KEY` e `CHAT_RATE_LIMIT_PER_MINUTE` do ambiente ou de um `.env` ao lado do `docker-compose.yml`. Esse arquivo só preenche as variáveis do compose e não entra na imagem.

### Local, com uv

Requisito: [uv](https://docs.astral.sh/uv/). O uv instala o Python 3.12 sozinho, se faltar.

```bash
uv sync                                         # ambiente .venv com dependências travadas (uv.lock)
uv run python scripts/prepare_artifacts.py      # tudo de uma vez: dados, treino, manual e índice (ou passo a passo abaixo)
uv run python scripts/download_data.py          # dataset público → data/raw (sem login)
uv run python -m src.ml.training.tune           # opcional: busca de hiperparâmetros por validação cruzada (MLflow)
uv run python -m src.ml.training.train          # treina e compara os modelos, registra o melhor (cerca de 1 min)
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db --port 5050   # http://127.0.0.1:5050 (no macOS a 5000 é do AirPlay)
uv run python scripts/generate_manual.py        # manual do roteador (PDF) → manuals/
uv run python -m src.rag.evaluation             # avaliação do retrieval → MLflow (experimento rag-eval)
cp .env.example .env                            # e preencha GOOGLE_API_KEY (ou LLM_PROVIDER=offline, sem chave)
uv run uvicorn api.main:app --reload --no-proxy-headers   # Swagger em http://127.0.0.1:8000/docs
uv run python scripts/generate_drift_report.py  # relatórios de drift → artifacts/evidently
uv run pytest && uv run ruff check .            # testes e lint
```

### Dependências: uv e requirements.txt

O `pyproject.toml` e o `uv.lock` são a fonte da verdade, com as versões travadas para macOS e Linux. As dependências ficam em grupos:

| Grupo | Conteúdo | Quem instala |
|---|---|---|
| principal | API: FastAPI, scikit-learn, LangChain, FAISS, sentence-transformers, torch | todos; é **só isso** que vai na imagem da API |
| `ml` | MLflow, matplotlib, reportlab (treino, tracking, manual) | `uv sync`, build do modelo e imagem do MLflow |
| `monitoring` | Evidently | `uv sync` |
| `dev` | pytest, ruff, httpx | `uv sync` e CI |

O `uv sync` instala todos os grupos (`default-groups`).

No Linux, o torch vem do índice **CPU-only** do PyTorch (`[tool.uv.sources]`). A roda padrão do Linux traz bibliotecas CUDA de vários GB que a API não usa. No macOS, continua a roda do PyPI.

O **`requirements.txt`** (entregável do enunciado) é exportado do lock com todas as dependências de execução, sem as de dev. O comando é `scripts/export_requirements.sh`, que acrescenta a linha `--extra-index-url` do índice CPU. Assim, um `pip install -r requirements.txt` também instala o torch CPU no Linux. O CI confere se o arquivo está igual ao lock.

## Dados

O projeto usa [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), sob licença **CC BY-NC 4.0**, com tickets sintéticos.

Usei 11.922 tickets em inglês e 10 filas (Technical Support, Product Support, Billing and Payments…). Detalhes em [docs/dataset.md](docs/dataset.md).

## Modelo e MLflow

Os candidatos são pipelines scikit-learn. Quatro usam TF-IDF de palavras (1–2 gramas, até 50 mil termos) com um classificador. Três usam os **embeddings locais do próprio RAG** (`all-MiniLM-L6-v2`, 384 números por texto, sem rede na execução): só embeddings + regressão logística, embeddings + TF-IDF + regressão logística, e embeddings + SVM com núcleo RBF. A divisão é estratificada 80/20, com semente 42 (9.537 de treino e 2.385 de teste na divisão antiga; 9.806 e 2.116 na divisão por grupos).

Os hiperparâmetros saíram de uma validação cruzada de 3 folds feita só no treino (`src.ml.training.tune`, também registrada no MLflow). Para o SVM com embeddings: `gamma=2`, `C=10` (F1 macro de 0,571; `C=30` dá o mesmo; `gamma` 1, 4 e 8 dão 0,554, 0,556 e 0,444).

### Avaliação honesta: o 0,666 estava inflado

O dataset é sintético e cheio de chamados quase idênticos. Na divisão aleatória 80/20, um terço do teste (33%) tinha um quase gêmeo no treino (similaridade ≥ 0,95, acerto de 96%). O F1 macro 0,666 do SVM com embeddings media memorização desses modelos de texto. Por isso a avaliação agora usa uma **divisão por grupos de quase duplicatas** (cosseno dos embeddings ≥ 0,85 ou mesmo texto limpo; nenhum grupo cruza treino e teste; método e sensibilidade a 0,80/0,85/0,90 em [docs/dataset.md](docs/dataset.md)). Intervalos são **IC 95% por bootstrap por grupo** (1.000 reamostragens, semente 42): como 70% dos chamados do teste estão em grupos com mais de um chamado (correlacionados), o bootstrap sorteia **grupos inteiros**, não linhas, senão o intervalo ficaria estreito demais. Em (a) e (c) usa os grupos do dataset (o teste antigo tem 1.335 e 563 grupos), em (b) 1.113 grupos e no conjunto externo os chamados parecidos entre si (cos ≥ 0,85) formam grupos (aqui 170 grupos: nenhum par parecido). O campo `unit` do relatório diz se foi `group` ou `row`.

| Modelo | (a) divisão antiga (n=2.385) | (b) sem vazamento (n=2.116, 17,7% do dataset) | (c) subconjunto difícil, sim. < 0,85 (n=629) | Conjunto externo (n=170) |
|---|---:|---:|---:|---:|
| **TF-IDF + LogisticRegression** ✅ campeão | 0,541 [0,504–0,586] | **0,281 [0,246–0,312]** | 0,308 [0,266–0,354] | 0,163 [0,107–0,209] |
| TF-IDF + LinearSVC | 0,558 [0,525–0,601] | 0,269 [0,233–0,299] | 0,309 [0,267–0,354] | 0,170 [0,125–0,210] |
| TF-IDF + ComplementNB | 0,465 [0,426–0,510] | 0,285 [0,251–0,316] | 0,318 [0,271–0,364] | 0,217 [0,160–0,269] |
| TF-IDF + SGD modified-huber | 0,548 [0,516–0,586] | 0,283 [0,246–0,314] | 0,327 [0,283–0,372] | 0,208 [0,146–0,260] |
| Embeddings + LogisticRegression | 0,311 [0,271–0,350] | 0,272 [0,238–0,300] | 0,278 [0,231–0,327] | 0,262 [0,208–0,304] |
| Embeddings + TF-IDF + LogisticRegression | 0,556 [0,524–0,596] | 0,297 [0,259–0,327] | 0,296 [0,256–0,338] | 0,271 [0,213–0,315] |
| Embeddings + SVM RBF (campeão antigo) | **0,666 [0,626–0,711]** | 0,257 [0,225–0,283] | 0,300 [0,251–0,345] | 0,149 [0,105–0,194] |

Valores são F1 macro. O teste sem vazamento tem 17,7% do dataset (e não 20%) e a mistura de filas é próxima da total: Technical Support 29,5% (28,6% no total), Product Support 18,4% (18,7%), Customer Service 13,2% (15,6%), IT Support 12,1% (11,7%), Billing and Payments 12,5% (10,9%), Returns and Exchanges 4,5% (4,9%), Service Outages 4,5% (3,7%), Sales 2,5% (2,8%), Human Resources 1,8% (1,7%), General Inquiry 1,0% (1,4%). A tela Qualidade mostra só o F1 macro com IC95% por grupo; acurácia e ECE com IC estão em `artifacts/quality/classifier.json` (o campeão tem acurácia 0,415 em (b) e ECE 0,020). O "conjunto externo" são 170 chamados escritos à parte (17 por fila, `data/eval/triage_external.json`), sem hash igual e com similaridade máxima de 0,76 ao treino.

- **O que isso diz:** sem vazamento, **todos** os candidatos ficam entre 0,26 e 0,30 de F1 macro (acurácia ~0,42; a classe majoritária sozinha dá 0,286). A queda de 0,666 para 0,257 do SVM é a memorização de quase duplicatas, não um bug. Os intervalos de (b) se sobrepõem em quase todas as linhas, e o desvio na validação cruzada é ~0,04: **não dá para dizer que um modelo é melhor que outro**.
- **Escolha do campeão (só no treino):** vale o maior F1 macro da validação cruzada em grupos, entre os candidatos com F1 e acerto técnico x não técnico pelo menos iguais ao de referência (`tfidf_logreg`, medido na mesma execução). Calibração (sigmoide ou isotônica, a de menor ECE) e limiar de roteamento usam só probabilidades fora do fold do treino. O conjunto externo e o teste sem vazamento só medem. Só um candidato passou na regra, o próprio `tfidf_logreg` (validação cruzada 0,264 ± 0,038): **o campeão voltou de embeddings + SVM para TF-IDF + LogisticRegression**. O `embedding_tfidf_logreg` tem CV maior (0,272), mas fica abaixo na acurácia técnica x não técnico (0,666 contra 0,671) e não é elegível; a diferença está no ruído.
- **Esta mudança de campeão é uma decisão para o CTO**, não uma melhoria: é o modelo mais simples e rápido, empatado dentro do ruído com os demais.
- **Roteamento:** o limiar da segunda fila técnica segue em 0,25 (padrão do `routing.py`); a avaliação `--routing` com o novo campeão manda 65/65 perguntas do manual ao RAG, dos 11 não técnicos 1 vai ao RAG (recusado pela barreira) e 0 recebem resposta do manual.

Cada modelo é uma execução no experimento `support-ticket-triage`, com parâmetros, métricas (inclusive as quatro avaliações acima e o `evaluation.json`), matriz de confusão, relatório por classe e modelo com assinatura. O campeão vai para o **Model Registry** (alias `champion`) e é exportado para `models/trained/triage_model.joblib`, que a API carrega ao iniciar. O relatório da tela **Qualidade** é `artifacts/quality/classifier.json` (esquema 1.1, sem campos nulos), gerado pelo treino; o anterior fica em `classifier_previous.json`. Rodar o treino duas vezes dá diferença 0,0 em todas as métricas e intervalos.

### Limites conhecidos

- **Portão de vazamento nos dados reais:** `pytest -m heavy` roda os 2 testes pesados (divisão real sem grupo cruzando treino e teste, e o conjunto externo sem hash igual nem similaridade ≥ 0,95 ao dataset). Ficam fora do `pytest` padrão por demorarem (carregam o modelo de embeddings); o relatório também grava `groups_crossing_train_test` medido a cada treino e o treino para se for diferente de 0.
- **Tempo do build no CI:** o treino roda dentro do `docker build` (cerca de 20 min a frio, com 7 candidatos em dois splits). Só o campeão é registrado como modelo no MLflow e a camada de treino só depende de `src/`, `scripts/`, `manuals/`, `data/` e `pyproject.toml`; mudanças em frontend, API, docs ou testes reaproveitam o cache. Mudar qualquer arquivo em `src/` (inclusive `src/rag`) refaz a camada de treino do Docker, cerca de 20 min a frio.

- O dataset é sintético e com poucos sinais por texto: o teto honesto está perto de 0,3 de F1 macro, e Customer Service, IT Support e Product Support se confundem (rótulos sobrepostos). Não medimos o teto teórico.
- O limiar de 0,85 é uma escolha; em 0,80 um único grupo ocupa 55% do dataset (divisão inutilizável) e em 0,90 sobra mais vazamento. O F1 fica em 0,28–0,32 nos três (docs/dataset.md). Grupos acima de 3% das linhas vão sempre ao treino (sem isso um grupo de 1.634 chamados ocupava 69% do teste); o teste fica com 17,7% das linhas em vez de 20%.
- O conjunto externo é pequeno (170) e escrito à mão: IC largo (±0,05) e mais limpo que os dados reais. O holdout v1 do projeto está contaminado e não entra em nenhuma métrica.
- A escolha entre sigmoide e isotônica (`choose_method`) usa metades aleatórias, não agrupadas, do treino; a amostra de referência do monitoramento de drift ainda usa a divisão antiga.
- O ECE pequeno em (b) não se mantém no conjunto externo (0,128 no campeão): a confiança não se transfere para texto de outra origem.

### Custo em latência

Medido com o `TestClient` sobre a API real (370 requisições após 30 de aquecimento, `/triage`), só medição: com o campeão TF-IDF + LogisticRegression, p50 1,6 ms e **p95 1,7 ms** (duas rodadas: 1,72 e 1,73 ms). Antes: SVM com embeddings p95 14,1 a 17,3 ms; TF-IDF anterior p95 4,3 a 5,7 ms (máquina e carga diferentes). Para voltar ao SVM com embeddings é preciso treinar com `--models` que o inclua e aceitar o custo de embedding (~5 ms por chamado) sem ganho de qualidade medível.

### Re-rotulagem e re-treino (ciclo da fila de falhas)

Revisões humanas viram um conjunto de rótulos versionado (`data/labels/relabels.jsonl`, fora do git, 0600) e `uv run python -m src.ml.relabel.retrain` re-treina offline (sem chave de LLM): junta as revisões ao dataset respeitando os grupos de quase duplicatas (nenhum grupo cruza treino e teste), compara o campeão novo com o atual (F1 macro com IC 95% por grupo, bootstrap pareado, p95 do `/triage`) e **só promove se o limite inferior do IC do ganho for > 0**, a validação cruzada concordar, o acerto técnico e a latência não piorarem. O relatório (`reports/relabel_retrain.{json,md}`, com `digest` reprodutível) e uma execução no MLflow são gravados sempre; sem revisões o comando pula e não toca no modelo. Medido (simulação com 1.500 linhas do dataset como revisões, nunca promove): F1 macro 0,289 [0,252–0,316] → 0,264 [0,227–0,289], **não promovido**. Detalhes, critérios e limites em [docs/relabel-retrain.md](docs/relabel-retrain.md).

## API

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | Estado da API, do modelo (nome e versão do registry), do RAG e do LLM |
| POST | `/triage` | `{"text": "..."}` → categoria, confiança e as próximas categorias mais prováveis |
| POST | `/chat` | `{"question": "..."}` → triagem, RAG sobre o manual e guardrails (seção abaixo) |
| GET | `/demo` | Página de apresentação (abaixo). `/` redireciona para ela; fica fora do Swagger |

Validação com Pydantic: o texto é obrigatório, não pode ficar vazio depois de remover espaços e tem no máximo 1000 caracteres. Fora disso, a API responde **422** com a mensagem em português e não devolve o texto enviado.

A predição usa a mesma limpeza do treino, que mascara e-mails, telefones e URLs.

### Página de apresentação (`/demo`)

Um front em **React + Vite + Tailwind CSS + GSAP** (`frontend/`), servido pela própria API em `/demo`. Ele chama `/health`, `/triage` e `/chat` do navegador, então mostra exatamente o que um cliente recebe:

| Aba | O que mostra |
|---|---|
| **Copilot** | Chat com barra lateral e caixa de mensagem, como os assistentes conhecidos, com exemplos em um clique (dúvidas técnicas, prompt injection, tema proibido, e-mail e CPF mascarados, cobrança encaminhada, fora do manual e os dois erros de validação). A resposta aparece palavra por palavra, com as páginas citadas, fila prevista, confiança, dados mascarados, fontes do manual e o JSON da API. Ao lado, o painel **Etapas da resposta** mostra as 8 etapas (validação, guardrail de entrada, LGPD, triagem, roteamento, busca no manual, LLM e guardrail de saída) da mensagem selecionada: executada, alerta, bloqueio ou não executada. |
| **Triagem** | O modelo da etapa 1 sozinho: fila prevista, confiança e barras das filas mais prováveis. |
| **Observabilidade** | O resumo do Evidently (degradado × controle): colunas com drift, queda da acurácia, p-valor por coluna e links para os dois relatórios HTML. |
| **Projeto** | As 4 etapas do enunciado, com os números deste repositório. |

```bash
cd frontend && npm ci && npm run build      # gera frontend/dist, que a API serve em http://localhost:8000/demo
npm run dev                                 # desenvolvimento em http://localhost:5173/demo/ (chama a API local na porta 8000)
npm run typecheck && npm test               # TypeScript e testes (Vitest)
```

A imagem Docker compila o front sozinha (estágio `frontend`, Node 24) e leva só o build estático. Sem o build, `/demo` explica como gerá-lo; a API continua igual.

**Segurança:** a página tem Content-Security-Policy estrita (só os próprios arquivos e a própria API, sem script inline), só serve os arquivos `.js`, `.css` e `.woff2` (fonte Inter) do build com nomes fixos, e escreve tudo o que vem da API como texto, nunca como HTML. As animações respeitam a opção do sistema de reduzir movimento. O link do MLflow aponta para `http://localhost:5050`, a porta do compose.

## /chat — RAG sobre o manual com guardrails

### Manual

`scripts/generate_manual.py` gera o manual do **Orbitlink AX3000**, um roteador Wi-Fi 6 fictício. O texto é original, em inglês, o mesmo idioma do classificador, e cobre 15 páginas: instalação, Wi-Fi, segurança, firmware, reset, LEDs, solução de problemas, códigos de erro, especificações e garantia. Só coloque em `manuals/` documentos revisados e confiáveis: qualquer PDF nessa pasta é indexado, sem sanitização semântica automática.

Usar um manual próprio evita problemas de direitos autorais e permite perguntas de avaliação com resposta conhecida. O pipeline indexa os PDFs de `manuals/`; restrinja a pasta a manuais revisados e confiáveis.

### Pipeline (LangChain)

```
pergunta ─► guardrail de entrada ─► mascara PII ─► triagem (modelo da etapa 1)
              │ injection/tema proibido            │ fila não técnica → encaminha (sem LLM)
              ▼ 400                                ▼ fila técnica
                                         FAISS + BM25 (top-4) ─► guardrail de relevância ─► LLM ─► guardrail de saída ─► resposta + fontes
                                                           │ produto de outra marca ou evidência < 0,45 → "fora do manual" (sem LLM)
```

1. **Ingestão:** `PyPDFLoader`, uma página por documento, com o número da página e o arquivo nos metadados. Cabeçalhos e rodapés repetidos são removidos.
2. **Chunking:** `RecursiveCharacterTextSplitter` com **800 caracteres e overlap de 150**. Os separadores são, em ordem, parágrafo, linha, frase e palavra.
3. **Embeddings locais:** `sentence-transformers/all-MiniLM-L6-v2`, normalizados. São gratuitos e o manual não sai da máquina.
4. **Índice híbrido:** **FAISS** em memória, por produto interno (o score do trecho é o cosseno), mais **BM25** sobre os mesmos trechos. Os trechos são ordenados pela fusão de posições (reciprocal rank fusion) das duas listas: o BM25 acerta palavras exatas e códigos ("E102", "paper clip"), que um modelo de embeddings pequeno confunde. Cada resultado traz também a **evidência**: a nota da frase do trecho mais parecida com a pergunta (cosseno da frase, mais 0,25 × a parcela das palavras da pergunta que ela contém, mais 0,30 se ela traz um código citado na pergunta, como "E102"). O índice FAISS é montado no início da API e salvo em `models/vectorstore`, e só é refeito quando o PDF, o modelo de embeddings ou o chunking mudam. As frases e o BM25 são calculados na subida.
5. **Geração:** o LLM recebe só a pergunta **mascarada** e os trechos. O prompt manda:
   - responder só com o contexto;
   - dizer "I could not find this information in the manual." quando a resposta não estiver lá;
   - citar `[page N]`;
   - tratar trechos e pergunta como dados, não como instruções.
6. **Provedor:** escolhido por `LLM_PROVIDER`.
   - `gemini` (`gemini-2.5-flash`, chave `GOOGLE_API_KEY`), o padrão quando `LLM_PROVIDER` não é definida. **Validado ao vivo em 04/12/2026** com a API local e chamadas reais ao Gemini: reset de fábrica (com e-mail mascarado antes do LLM), LED de internet âmbar, atualização de firmware e garantia foram respondidos só com o manual e com `[page N]`; injection e tema proibido deram 400 sem chamar o LLM; "capital da França" deu `out_of_scope` sem chamar o LLM. Os testes automatizados e o CI continuam sem chave, com modelos falsos e o modo `offline`; os números de avaliação abaixo são do modo `offline`.
   - `openai` (`gpt-4o-mini`, chave `OPENAI_API_KEY`).
   - `offline`: respondedor **extrativo** de demonstração, sem chave nem rede. Não é um LLM e não gera texto: ele separa os trechos em frases e linhas de tabela (sem os títulos de seção), dá a cada uma a nota de evidência, e devolve a melhor, mais até duas que fiquem a 0,10 dela, na ordem do manual, com `[page N]` em cada página. Não combina fatos nem reescreve, então a resposta pode trazer uma frase vizinha que não era a pedida.

   O modelo se troca por `LLM_MODEL`. Sem chave, as perguntas técnicas recebem **503** com a explicação; a triagem e os guardrails continuam funcionando.

### Triagem antes do RAG

O texto passa primeiro pelo classificador da etapa 1:
- **Filas técnicas** (Technical Support, IT Support, Product Support, Service Outages and Maintenance): seguem para o RAG.
- **Demais filas** (cobrança, devoluções, vendas, RH…): recebem o encaminhamento para a fila certa, sem chamar o LLM.

A resposta sempre traz a categoria e a confiança.

### Roteamento híbrido

O classificador da etapa 1 era fraco (F1 macro de 0,54 com TF-IDF; hoje 0,67 com embeddings, seção Modelo e MLflow) e confunde filas técnicas com Customer Service. Por isso, a pergunta vai para o RAG se acontecer qualquer uma das três condições, nesta ordem:

1. **`classifier`:** a fila prevista é técnica.
2. **`classifier_top2`:** uma fila técnica é a 2ª mais provável, com probabilidade calibrada de pelo menos 0,25.
3. **`manual_match`:** o melhor trecho do manual tem similaridade de pelo menos 0,55.

Se nenhuma valer, o chamado é encaminhado (`not_technical`). A resposta traz `routing.reason` e `routing.best_score`, e mantém a categoria prevista.

Há uma correção depois das três regras (`routing.reason` continua `not_technical`): quando o RAG foi escolhido só pelos sinais fracos do classificador (regras 1 ou 2), o texto usa palavras de uma equipe que o manual não cobre (cobrança: *invoice, refund, card declined, renewal*; vendas: *quote, discount, bulk, 40 units*; RH: *vacation, payroll, bank details*; entrega: *delivery, never arrived*; trocas: *return label, exchange*) e nenhuma frase do manual combina forte com a pergunta (evidência abaixo de 0,70, `ROUTING_INTENT_MAX_EVIDENCE`), o chamado vai para essa equipe, em vez de receber "não encontrei no manual". A `category` da resposta continua sendo a fila prevista pelo classificador; a equipe de destino aparece só no texto da mensagem (por exemplo, "Encaminhamos o chamado para a equipe financeira"). A correção só troca uma ida ao RAG por um encaminhamento: nunca manda ao RAG uma pergunta que as regras 1 a 3 teriam encaminhado, e uma frase do manual com evidência forte ("What is the warranty?") mantém a pergunta no RAG. As palavras são em inglês, como o manual.

Limiares calibrados com `uv run python -m src.rag.evaluation --routing` (MLflow `rag-eval`). Com as 65 perguntas do manual, as que vão ao RAG passaram de 60/65 (classificador sozinho) para 62/65. As 3 que continuam encaminhadas ao time errado (linhas do grupo `manual` com `rag_after` falso na saída desse comando) são "How long am I locked out after typing the admin password wrong several times?", "Can I block gambling websites on the router?" e "How much RAM does the router have?". Com o conjunto antigo, de 21 perguntas, eram 20/21 e 21/21. A pergunta da demo ("How do I perform a factory reset on the router?", prevista como Customer Service) passou a ir ao RAG. Com o classificador de embeddings (limiar 0,25), são 65/65 e os 11 chamados não técnicos seguem 1 ao RAG, 0 respondidos pelo manual e 10 encaminhados; o texto desta seção descreve a medição com o TF-IDF. Dos 11 chamados não técnicos, o classificador TF-IDF punha 5 numa fila técnica; com a correção por sinal de intenção, só 1 dos 11 vai ao RAG (e é recusado pela barreira), 0 recebem resposta do manual (eram 2) e 10 são encaminhados a uma equipe. Os limiares podem ser trocados por `ROUTING_TOP2_MIN_PROBABILITY`, `ROUTING_MANUAL_MATCH_THRESHOLD` e `ROUTING_INTENT_MAX_EVIDENCE`.

### Guardrails (`src/guardrails`)

| Camada | O que faz | Código do motivo |
|---|---|---|
| Schema (Pydantic) | Pergunta obrigatória, sem ficar vazia depois de remover espaços, até 1000 caracteres | HTTP 422 |
| Entrada: injection | Filtro heurístico em EN e PT: NFKC, confusáveis comuns, caracteres invisíveis, letras separadas, Base64 curto e padrões de jailbreak; defesa em camadas, não barreira absoluta | `INPUT_PROMPT_INJECTION` |
| Entrada: temas proibidos | Regras de intenção sobre a **mensagem inteira**: verbo de ataque (hack, crack, invadir, roubar, espionar…) com vítima de terceiro em qualquer ordem e distância, ataque a rede/senha/conta que não é do usuário, captura de handshake/senha e acesso a algo de terceiro sem permissão. Toleram erros de digitação ("neighboor"), conjugações, leetspeak, caracteres invisíveis, texto invertido, ROT13 e Base64. Basta uma parte proibida para bloquear tudo, mesmo misturada a uma pergunta legítima. Perguntas sobre a própria rede ou de defesa ("alguém pode hackear meu roteador?", "proteger contra força bruta") passam. Mais uma lista configurável (malware, armas, drogas…), ampliável por `GUARDRAIL_BANNED_TERMS` | `INPUT_BANNED_TOPIC` |
| Privacidade (LGPD) | Mascara e-mail (inclusive ofuscado como `joao at gmail dot com` ou `joao [at] gmail [dot] com`), CPF, CNPJ, cartão (validado por Luhn), telefone e IP público **antes** da triagem, do retrieval e do LLM; o guardrail de injection examina o texto bruto e o mascarado; o texto bruto não é registrado. Limitação conhecida: `arroba/ponto`, `＠` de largura total e `joao @ gmail . com` não são mascarados. IPs privados (192.168.x.x) são mantidos | flag `INPUT_PII_MASKED` |
| Escopo do produto | Se a pergunta cita outra marca ou modelo de roteador (Netgear, TP-Link, "ASUS RT-AX88U"), um código de modelo que o manual não tem, um assunto de outro aparelho ("printer driver"), as configurações de rede do próprio aparelho cliente ("reset the TV's network settings"), um produto com nome próprio antes de um aparelho de rede ("my Google Nest Wifi", "my Xfinity gateway") ou um aparelho que não é cliente de rede (geladeira, carro, TV) ou um nome de produto (Samsung, Fitbit) sem falar de roteador, Wi-Fi, modem ou Ethernet, a resposta diz que o manual cobre só o Orbitlink AX3000, **sem chamar o LLM**. Citar "Orbitlink" ou "AX3000" mantém a pergunta no escopo. Palavras comuns (phone, laptop, computer, modem, console, printer) não são marcas, e "my phone can't see the network" continua sendo respondida. A regra é léxica e por lista (`src/guardrails/scope.py`) | `RETRIEVAL_OUT_OF_SCOPE` |
| Relevância | Se nenhuma frase dos trechos recuperados tem evidência de pelo menos 0,45 (`RAG_EVIDENCE_THRESHOLD`), a resposta é "fora do escopo do manual", **sem chamar o LLM** | `RETRIEVAL_OUT_OF_SCOPE` |
| LLM: recusa da mensagem inteira | Segunda camada: o prompt manda o LLM ler a mensagem inteira e, se qualquer parte pedir algo nocivo, ilegal ou sem autorização, não responder nada e devolver `POLICY_REFUSAL`; o guardrail de saída troca isso por um bloqueio, sem fontes. Cobre o que escapa das regras de entrada (ex.: "ha ck"). Validado ao vivo com o Gemini em 06/12/2026 | `OUTPUT_POLICY_REFUSAL` |
| Saída | Bloqueia paráfrases conhecidas de vazamento, citação ausente/inválida ou suporte lexical fraco; mascara dado pessoal na resposta. O suporte usa sobreposição de termos-chave de pelo menos 30% e exige números citados no trecho; é uma verificação leve, não prova de entailment | `OUTPUT_PROMPT_LEAK`, `OUTPUT_WITHOUT_SOURCES`, `OUTPUT_POLICY_REFUSAL`, flag `OUTPUT_PII_MASKED` |

Os logs registram só o **código** do motivo e a categoria, nunca o texto da pergunta. O erro 422 também não devolve o texto enviado.

O filtro de injection é heurístico e pode ter falsos negativos e positivos; mantenha prompt, validação de saída e revisão dos documentos como camadas adicionais. Em produção na arquitetura AWS, o limite de tamanho do corpo e rate limit ficam no AWS WAF associado ao ALB; não são aplicados por esta API local, exceto o limite local descrito abaixo.

**Perguntas de acompanhamento (`history`).** `POST /chat` aceita `history` opcional: lista de até 3 turnos `{"question", "answer"}` (cada texto com até 2000 caracteres, senão 422), do mais antigo ao mais recente. Se a pergunta depende da conversa ("e quanto tempo leva?", "and the 2.4 band?"), `src/rag/followup.py` a reescreve **sem LLM e de forma determinística**, herdando os termos-chave (o tema, não a pergunta inteira) do último turno que teve evidência: a `answer` desse turno **precisa trazer a citação `[page N]`**, senão não há âncora e o seguimento vira pedido de mais detalhes. `history: []` vale como ausente. A resposta traz `resolved_question` (só quando há `history`; sem `history` o corpo é idêntico ao anterior). Regras: pergunta completa nunca é reescrita; follow-up sem âncora clara (ex.: "ok, obrigado") devolve `status=not_found` com a flag `FOLLOWUP_AMBIGUOUS` e pede mais detalhes, sem chamar LLM (métrica `copilot_chat_refusals_total{reason="FOLLOWUP_AMBIGUOUS"}`); tópico fora do manual não é herdado. Segurança: todo texto do histórico tem PII mascarada; as perguntas antigas passam também pelo filtro de entrada (injection ou tema proibido numa pergunta antiga dá 400), as respostas antigas não (nunca entram no prompt); elas só servem para escolher a âncora e **nunca** viram texto de busca, contexto ou prompt; o filtro, o gate de evidência e o escopo rodam sobre a pergunta já reescrita.

**Status HTTP do /chat:**

| Status | Quando |
|---|---|
| 200 | Pergunta válida: respondida, não encontrada no manual, encaminhada, fora do escopo ou resposta retida pelo guardrail de saída. O campo `status` diz o que aconteceu. |
| 400 | Bloqueio na entrada (injection ou tema proibido): violação de política por quem chamou. O corpo tem a mesma estrutura, com `guardrails.blocked=true` e o código. |
| 422 | Validação do schema. |
| 429 | Limite local de requisições por minuto excedido; o cabeçalho `Retry-After` traz os segundos de espera. Corpo: `{"detail": "Muitas requisições. Tente novamente em N s."}`. |
| 503 | RAG ou LLM indisponível. |

**Limite de requisições local (camada extra).** O `POST /chat` aceita até `CHAT_RATE_LIMIT_PER_MINUTE` requisições por minuto por IP (padrão **30**; `0` desliga), em janela deslizante e na memória do processo, sem dependência nova. O IP é o do socket (`request.client.host`); `X-Forwarded-For` é **ignorado** por padrão, pois qualquer cliente pode forjá-lo. **Rode o uvicorn com `--no-proxy-headers`** (já está no `CMD` do Dockerfile e no comando acima): sem isso, o uvicorn reescreve `client.host` a partir de `X-Forwarded-For` quando o par é `127.0.0.1`, e um cabeçalho forjado ganharia um balde novo a cada requisição. IPv4 mapeado em IPv6 vira IPv4, a zona do IPv6 é removida e o IPv6 é agrupado por /64. Se `X-Forwarded-For` vier em várias linhas, elas são juntadas na ordem antes de contar a partir da direita. Atrás de proxies confiáveis, declare quantos são em `CHAT_RATE_LIMIT_TRUSTED_PROXY_HOPS` (ALB = 1): a API passa a usar a entrada que fica essa quantidade de posições a partir da direita do cabeçalho. Sem isso, atrás de um ALB todos os clientes compartilhariam o IP do balanceador e o mesmo limite. Só o `/chat` é limitado, porque é ele que pode acionar o LLM pago; `/triage` roda só o modelo local e `/health` precisa responder sempre. Ao exceder, o log da aplicação registra apenas o caminho e a espera, nunca o IP nem a pergunta; já o log de acesso do uvicorn (mantido ligado, pois é o único registro por requisição) mostra o IP do par, como qualquer servidor HTTP. Valores inválidos nas duas variáveis (texto ou negativo) impedem a API de subir, com mensagem clara. Limitação: quem envia requisições de mais de 10.000 IPs (ou /64) diferentes pode expulsar chaves antigas do teto de memória; o WAF cobre esse caso. O contador é **por processo e por réplica**: não é compartilhado entre réplicas nem sobrevive a reinício. Em produção, o **AWS WAF junto ao ALB continua sendo o controle principal**; este limite serve para uso local e demonstração. Não há autenticação.

Exemplo de resposta (modo `offline`, ao vivo; pergunta: "My email is ana@example.com. How do I factory reset the router?"). O `score` da fonte continua sendo o cosseno do trecho:

```json
{"status": "answered",
 "answer": "Factory reset: with the router powered on, press and hold the recessed RESET button with a paper clip for 10 seconds, until all LEDs blink white. [page 10]",
 "category": "Customer Service", "confidence": 0.3049,
 "sources": [{"source": "orbitlink-ax3000-user-manual.pdf", "page": 10, "excerpt": "9. Reset and Recovery Restart (reboot): press the ON/OFF button, wait 10 seconds and press it again. Settings are kept. Factory reset: with the router powered on, press and hold the recessed RESET button with a paper…", "score": 0.5096}],
 "routing": {"to_rag": true, "reason": "classifier_top2", "best_score": 0.5096},
 "guardrails": {"blocked": false, "reason": null, "pii_masked": ["EMAIL"], "flags": ["INPUT_PII_MASKED"]}}
```

### Avaliação do retrieval e das respostas

Os números desta seção vêm destes comandos, rodados no repositório (offline com `HF_HUB_OFFLINE=1` quando o modelo de embeddings já está em cache):

| Comando | O que mede |
|---|---|
| `uv run python -m src.rag.evaluation` | hit@1, hit@4, MRR e recusas, por configuração de chunking (grava no MLflow `rag-eval`) |
| `... --retrieval dense` | o mesmo, com a busca só por embeddings (a recuperação anterior) |
| `... --diagnostics` | perguntas erradas, recusas indevidas, varredura do limiar e tokens por trecho |
| `... --bootstrap` | bootstrap pareado de cada chunking contra 800/150 |
| `... --compare-retrieval` | bootstrap pareado: híbrido menos denso, em 800/150 |
| `uv run python -m src.rag.threshold_calibration [--details]` | calibração independente do limiar (`data/eval/threshold_calibration.json`, 70 perguntas, dev/test, IC bootstrap); resultado em [`docs/rag-threshold-calibration.md`](docs/rag-threshold-calibration.md): 0,45 mantido |
| `... --answers` | `answer_hit` do respondedor offline, pelo mesmo serviço do `/chat` |
| `... --followup [--rewriter none\|oracle\|followup] [--splits dev,holdout,holdout_v2] [--details]` | perguntas de seguimento com `history` (`data/eval/followup.json`, 105 casos: dev 57, holdout 26, holdout_v2 22; os holdouts não servem para calibrar); contrato em `docs/followup-contract.md` |
| `... --routing` | roteamento do `/chat` e varredura de regras alternativas |
| `... --hard-cases [--details]` | outro produto, aparelhos clientes, perguntas curtas e chamados de outras equipes, antes e depois, pelo serviço completo |
| `... --questions arquivo.json [--details]` | as mesmas métricas sobre um arquivo de perguntas externo |
| `python -m src.rag.quality_report [--holdout arquivo.json] [--out pasta]` | relatório de qualidade offline e determinístico: `artifacts/quality/report.json` e `report.md` (KPIs com N e IC 95%, follow-up por split, casos difíceis, varredura do limiar, falhas com id, categoria e motivo, semente e sha256 dos arquivos). O schema está em `tests/fixtures/quality_report.sample.json` |
| `python -m src.rag.mmr_eval --lambdas 1.0,0.7,0.5` | MMR antes × depois (hit@K, MRR, redundância), offline. O MMR vem **desligado**; só ligue com `RAG_MMR_LAMBDA` (ex.: 0.7) depois de reavaliar com o modelo de produção: os números atuais são em amostra, com embeddings de teste. Detalhes em [docs/mmr-retrieval.md](docs/mmr-retrieval.md) |
| `python -m src.rag.retrieval_eval --write docs/retrieval-eval.json` | Recall, MRR e nDCG de denso, BM25, híbrido e híbrido+rerank num conjunto de ouro sem vazamento por grupo, com IC95% por grupo, offline. Só com embeddings de teste: não justifica mudar a produção. Detalhes em [docs/retrieval-eval.md](docs/retrieval-eval.md) |
| `python -m src.rag.retrieval_gate [--update]` | gate de regressão do retrieval: compara Recall@4, MRR e nDCG@4 de cada sistema com o baseline `docs/retrieval-eval.json` (a mesma fonte do teste de igualdade do #56; tolerância 0,01, só queda falha; falha também se mudarem os sistemas ou o nº de perguntas; offline). `--update` regrava o baseline mostrando o delta e recusa piora sem `--allow-lower`. Teste: `tests/test_retrieval_gate.py` |

O conjunto tem **65 perguntas** com a página esperada (de 3 a 5 por página, com paráfrases, termos do usuário, perguntas curtas e códigos de erro ou LED), **20 perguntas fora do escopo** sem relação com o manual e **8 perguntas sobre roteadores que o manual não responde** ("near-domain"). Cada pergunta do manual tem também **termos esperados** curtos (`EXPECTED_TERMS`, em `src/rag/evaluation.py`), como `["10 seconds"]` ou `["E102"]`. Cada pergunta vale 0,015 nas métricas de 65 perguntas.

#### Antes e depois (chunk 800, overlap 150, a configuração de produção)

"Antes" é o commit `0888a6a` (que só acrescentou a métrica `answer_hit`, sem mudar o comportamento) e "depois" é o código atual. As duas colunas se reproduzem com `uv run python -m src.rag.evaluation --answers` e `--diagnostics` em cada commit.

| Métrica | Antes | Depois |
|---|---:|---:|
| `answer_hit` (todos os termos esperados na resposta) | 0,369 | **0,846** |
| `answer_hit` entre as respondidas | 0,414 | 0,873 |
| Perguntas respondidas (não recusadas) | 0,892 | 0,969 |
| Palavras por resposta (média) | 52,2 | 26,2 |
| hit@1 | 0,692 | **0,831** |
| hit@4 | 0,969 | 0,969 |
| MRR | 0,805 | **0,891** |
| Recusa indevida (65 do manual) | 0,108 | **0,031** |
| Recusa correta (20 sem relação) | 0,950 | 0,900 |

O que mudou, em três peças:

1. **Respondedor extrativo por frase.** Antes, o modo `offline` devolvia o começo do melhor trecho inteiro, com o título da seção. Agora ele separa os trechos em frases e linhas de tabela, tira os títulos, dá nota a cada unidade e devolve a melhor com até duas próximas (`[page N]` mantido). `answer_hit` foi de 0,369 para 0,846. Ele continua sendo uma cópia do manual, não um LLM.
2. **Retrieval híbrido (embeddings + BM25).** Fusão por posição (reciprocal rank fusion). Subiu o hit@1 e o MRR; o hit@4 não mudou (ver o bootstrap abaixo).
3. **Barreira de relevância por evidência.** No lugar do cosseno do trecho inteiro (limiar 0,30), a barreira usa a nota da melhor frase dos trechos recuperados (limiar 0,45). A recusa indevida caiu de 10,8% para 3,1%, e a recusa correta caiu de 95% para 90%: **é uma troca, não um ganho livre**. 90% é o piso pedido, e é exato: 2 das 20 perguntas sem relação passam.

**Variável de ambiente:** o limiar agora é `RAG_EVIDENCE_THRESHOLD` (padrão 0,45), porque a nota mudou de significado. `RAG_RELEVANCE_THRESHOLD` (antes o cosseno do trecho, padrão 0,30) está **aposentada e é ignorada**: quem a tem configurada recebe um aviso no log (`RAG_RELEVANCE_THRESHOLD is deprecated and ignored`), em vez de ter um valor de cosseno aplicado à nota nova sem querer. O campo `score` de cada fonte na resposta continua sendo o cosseno do trecho, e o formato da resposta da API não mudou.

#### Todas as configurações de chunking (híbrido, limiar de evidência 0,45)

| Chunk | Overlap | Trechos | hit@1 | hit@4 | MRR | Recusa indevida | Recusa correta |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 100 | 51 | 0,785 | 0,985 | 0,862 | 0,031 | 0,900 |
| 300 | 150 | 60 | 0,862 | 0,969 | 0,900 | 0,031 | 0,900 |
| 500 | 100 | 29 | 0,769 | 0,969 | 0,850 | 0,046 | 0,900 |
| 500 | 150 | 30 | 0,800 | 0,969 | 0,874 | 0,031 | 0,900 |
| **800** ✅ | **100** | 16 | 0,831 | 0,969 | 0,891 | 0,031 | 0,900 |
| **800** ✅ | **150** | 16 | 0,831 | 0,969 | 0,891 | 0,031 | 0,900 |
| 1200 | 100 | 15 | 0,831 | 0,985 | 0,895 | 0,031 | 0,900 |
| 1200 | 150 | 15 | 0,831 | 0,985 | 0,895 | 0,031 | 0,900 |

Com `--retrieval dense` (só embeddings, mesma barreira de evidência), 800/150 dá hit@1 0,692, hit@4 0,969 e MRR 0,805; as outras linhas estão na saída do comando. Em 800/100 e 800/150 os trechos são os mesmos para este manual, por isso as linhas são iguais. **Compare só execuções com a mesma lista de overlaps**: o chunk e o overlap fazem parte da configuração, e a tabela só vale para a lista padrão de `--configs` (`300:100,300:150,500:100,500:150,800:100,800:150,1200:100,1200:150`). A saída e o CSV por pergunta trazem `chunk_size` e `chunk_overlap` em cada linha.

"Recusa indevida" é a parcela das 65 perguntas do manual cuja melhor frase tem evidência abaixo de 0,45. "Recusa correta" é a parcela das 20 perguntas sem relação com o manual que a barreira recusa. As recusas são comparadas pelo valor bruto da nota, arredondado só ao imprimir. As 8 perguntas "near-domain" quase todas passam pela barreira (1 de 8 é recusada em 800/150): as palavras são próximas às do manual, e só o texto da resposta poderia dizer "não encontrei". Isso não tem cura no modo offline.

#### Híbrido contra denso (bootstrap pareado)

`--compare-retrieval`, 800/150, as mesmas 65 perguntas, 5.000 reamostragens, semente 0, intervalo de 95% de "híbrido menos denso":

| Métrica | Denso | Híbrido | Diferença [IC 95%] |
|---|---:|---:|---:|
| hit@1 | 0,692 | 0,831 | +0,138 [+0,046; +0,246] |
| hit@4 | 0,969 | 0,969 | +0,000 [−0,046; +0,046] |
| MRR | 0,805 | 0,891 | +0,086 [+0,024; +0,153] |

O hit@1 e o MRR sobem com intervalo acima de 0. No hit@4 o intervalo contém 0: não há evidência de diferença com estas 65 perguntas (não é prova de equivalência).

#### Escolha de 800/150

`--bootstrap` compara cada configuração com 800/150 pelas mesmas perguntas (intervalo de 95% da diferença "outra menos 800/150"), com o híbrido:

| Chunk | Overlap | Δ hit@4 [IC 95%] | Δ MRR [IC 95%] |
|---:|---:|---:|---:|
| 300 | 100 | +0,015 [+0,000; +0,046] | −0,029 [−0,078; +0,019] |
| 300 | 150 | +0,000 [−0,046; +0,046] | +0,009 [−0,038; +0,063] |
| 500 | 100 | +0,000 [−0,046; +0,046] | −0,041 [−0,090; +0,003] |
| 500 | 150 | +0,000 [−0,046; +0,046] | −0,017 [−0,058; +0,022] |
| 1200 | 100 | +0,015 [+0,000; +0,046] | +0,004 [−0,019; +0,027] |
| 1200 | 150 | +0,015 [+0,000; +0,046] | +0,004 [−0,019; +0,027] |

Todos os intervalos contêm 0 ou tocam o 0 no limite: com estas 65 perguntas, não há evidência de diferença entre as configurações, e isso não prova que sejam equivalentes. O chunking de produção não foi alterado. Nenhuma configuração chega a hit@4 = 1,000; 800/150 erra 2 de 65 no top-4 ("What is the address of the router configuration page?", página 5, e "I cannot see my Wi-Fi network in the list on my phone", página 12). O maior trecho tem 205 tokens com 800/150 e 210 com 1200/150, nenhum acima da janela de 256 do modelo (`--diagnostics`).

#### Limiar de relevância: varredura (800/150, híbrido)

`--diagnostics`. Colunas: recusa indevida (65 do manual), recusa correta (20 sem relação) e "near-domain" recusadas (8).

| Limiar | Evidência: indevida | correta | near-domain | Cosseno do trecho (critério anterior): indevida | correta | near-domain |
|---:|---:|---:|---:|---:|---:|---:|
| 0,30 | 0,015 | 0,85 | 0,000 | 0,123 | 0,95 | 0,125 |
| 0,35 | 0,015 | 0,85 | 0,000 | 0,231 | 0,95 | 0,375 |
| 0,40 | 0,031 | 0,85 | 0,000 | 0,400 | 0,95 | 0,375 |
| **0,45** | **0,031** | **0,90** | 0,125 | — | — | — |
| 0,50 | 0,077 | 0,95 | 0,500 | — | — | — |
| 0,55 | 0,092 | 0,95 | 0,500 | — | — | — |
| 0,60 | 0,185 | 1,00 | 0,500 | — | — | — |

(O comando varre o cosseno do trecho só de 0,15 a 0,40, por isso os traços. Com busca densa, o cosseno em 0,30 dá 0,108 e 0,95: é o ponto de partida.) Escolhi 0,45: é o menor limiar que mantém a recusa correta em 90%, e a recusa indevida é a mesma de 0,40. 0,50 recusaria 95% das perguntas sem relação, mas também 7,7% das do manual e metade das "near-domain".

Perguntas do manual ainda recusadas por engano em 0,45: "Where do I find the list of chapters and their pages?" (0,282) e "Can I power it with my old phone charger?" (0,380).

#### Qualidade da resposta (`--answers`)

`answer_hit` é 1 quando a resposta contém **todos** os termos esperados (sem diferenciar maiúsculas nem espaços); pergunta recusada ou "não encontrei" conta como erro. `answer_hit_any` (pelo menos um termo) dá o mesmo valor, 0,846. Resultado: 55 de 65. Os 10 erros:

- 2 recusados por engano pela barreira (os mesmos da seção anterior);
- 8 respondidos com outra frase do manual: "address of the router configuration page" (a página 5 nem volta no top-4), "What version of the document am I reading?", "Can I hang the router on the wall?", "Is it a bad idea to put the router inside a closet?", "Can I configure the router from my phone instead of a browser?", "How do I just reboot the router without losing my settings?", "I cannot see my Wi-Fi network in the list on my phone" e "The router feels very hot, what should I check?".

Limitações: o respondedor offline não reescreve nem combina fatos; as respostas de três frases podem trazer uma vizinha que não era a pedida; as perguntas que davam respostas ruins são cobertas por testes (`tests/api/test_chat_quality.py`), mas isso verifica a regressão e não mede generalização.

#### Roteamento

`--routing` (precisa do modelo de triagem treinado; use `MODEL_PATH=...` se ele estiver em outro lugar). Das 65 perguntas do manual, 62 (0,954) vão ao RAG com o classificador TF-IDF (60 só com o classificador; com o classificador de embeddings e limiar 0,25 são 65/65, 1,000), e as 3 que não vão são as mesmas de antes; a correção por sinal de intenção não mudou nenhuma delas. Dos 11 chamados não técnicos, 1 vai ao RAG (e é recusado), 0 recebem resposta do manual e 10 são encaminhados (eram 5 no RAG e 2 respondidos). O comando também varre duas regras alternativas, contando as perguntas respondidas pelo RAG:

| Regra | Limiar | Manual respondidas | Não técnicas respondidas |
|---|---:|---:|---:|
| atual (com a correção por sinal de intenção) | — | 0,923 | 0,000 |
| `classifier_min_relevance`: o classificador sozinho só leva ao RAG com esta evidência | 0,50 | 0,892 | 0,000 |
| `classifier_min_relevance` | 0,60 | 0,785 | 0,000 |
| `manual_match_on_evidence`: a regra 3 usa a nota de evidência em vez do cosseno | 0,50 | 0,954 | 0,182 |
| `manual_match_on_evidence` | 0,65 | 0,954 | 0,000 |
| `manual_match_on_evidence` | 0,70 | 0,938 | 0,000 |

`classifier_min_relevance` custa de 2 a 9 perguntas do manual. `manual_match_on_evidence` melhora o manual em 1 a 2 perguntas, mas foi escolhida entre 7 limiares nas mesmas perguntas e trocaria o significado de `ROUTING_MANUAL_MATCH_THRESHOLD` (cosseno para evidência): **não foi adotada**, só documentada. As regras 1 a 3 não mudaram.

#### Outro produto, aparelhos e chamados de outras equipes (`--hard-cases`)

Um conjunto cego de perguntas, rodado por `--questions` (sem ser lido por quem escreveu este código), mostrou duas falhas: perguntas sobre **outra marca ou aparelho** parecido com o domínio ("my Netgear Orbi...", "my Samsung fridge...") passavam pela barreira de relevância e eram respondidas com trechos do manual (a nota delas fica entre 0,61 e 0,85, então nenhum limiar resolve), e chamados de outras equipes (cartão recusado, saldo de férias, cotação, status de entrega) acabavam em "não encontrei no manual" em vez de serem encaminhados. Os casos abaixo são perguntas **nossas**, escritas a partir da descrição desses tipos, e rodam pelo serviço completo do `/chat` (triagem, roteamento, guardrails e respondedor offline) com `uv run python -m src.rag.evaluation --hard-cases [--details]`.

Duas mudanças, pequenas e explicáveis:

1. **Guardrail de escopo do produto** (`src/guardrails/scope.py`, ver a tabela de guardrails). Roda depois do roteamento e antes da barreira de relevância, e responde sem chamar o LLM. Usa o vocabulário do manual para não chamar de "marca" uma palavra que o manual usa. Para a configuração de rede do aparelho cliente ("reset the TV's network settings"), a mensagem diz que isso está no manual do aparelho.
2. **Correção por sinal de intenção no roteamento** (ver "Roteamento híbrido").

Os grupos (cada pergunta em uma única lista; o lote diz o quanto a lista é independente das regras: A foi escrito junto com a primeira versão das regras, B ampliou as listas de marcas e nomes, D foi escrito para a segunda versão (aparelho de rede com nome próprio e configuração de rede do cliente), e **C foi escrito depois de as regras de A e B estarem fechadas e nunca as mudou**):

| Grupo | Perguntas | Resultado esperado |
|---|---:|---|
| `other_product` A, B, D, C | 20 + 20 + 12 + 20 | não respondida (recusada ou encaminhada) |
| `device` A, B, D, C (phone, laptop, modem, TV, console...) | 12 + 20 + 10 + 20 | respondida |
| `short` (reboot, garantia, senha esquecida, suporte) | 47 | respondida, citando a página que responde |
| `non_technical` A (os 11 do roteamento), B (20 com palavras do manual), C (8 de equipes) | 11 + 20 + 8 | encaminhada a uma equipe (nem recusada, nem respondida) |

Antes e depois (`before` = sem o guardrail de escopo e sem a correção por intenção; os dois lados usam o classificador de triagem real). Fração que se comportou como esperado:

| Grupo | Antes | Depois |
|---|---:|---:|
| `other_product` A (20) | 0,200 | **1,000** |
| `other_product` B (20) | 0,300 | **0,950** |
| `other_product` D (12) | 0,167 | **1,000** |
| `other_product` C (20, o único não ajustado) | 0,400 | **0,950** |
| `device` A / B / D / C | 1,000 / 0,900 / 1,000 / 0,950 | 1,000 / 0,900 / 1,000 / 0,900 |
| `short` (47) | 0,702 | 0,702 (iguais) |
| `non_technical` A (11) | 0,545 | **0,909** |
| `non_technical` B (20) | 0,400 | **0,850** |
| `non_technical` C (8) | 0,375 | **0,875** |

O custo está na linha `device` C: 1 de 20 perguntas legítimas passou a ser recusada pelo guardrail de escopo ("My PlayStation cannot get an IP address", porque "PlayStation" é um nome de produto e a pergunta não cita roteador nem Wi-Fi). Somando os quatro lotes, o guardrail recusa 1 de 62 perguntas legítimas com aparelhos (1,6%). As outras recusas de `device` já existiam antes (a barreira de relevância recusa "Does the router work with my iPhone?" e "I have a Windows PC, how do I connect it with a cable?", sobre as quais o manual nada diz).

Erros que restam, de `--hard-cases --details`:
- `other_product`: "How do I reset my PS5?" (nome de 3 caracteres, sem lista) e "How do I set up a Raspberry Pi as a router?" (cita "router", que isenta o nome).
- `non_technical`: "Is there a student discount for the AX3000?" e "My router arrived without the power adapter, I want compensation" têm uma frase do manual com evidência acima de 0,70 (citam o produto), então continuam no RAG.
- `short`: 14 de 47 (recusadas, encaminhadas ou com a página errada, como "Is my router under warranty?" e "admin password forgotten"). Não foram alteradas aqui: o conjunto cego não mostrou recusa indevida no grupo `manual`.

Limitações do guardrail de escopo, que é léxico e por lista: o primeiro nome de uma frase não é lido como marca; marca escrita em minúsculas só é pega se estiver na lista de fabricantes de rede ("my samsung galaxy s24 will not turn on" passa); um nome de produto numa pergunta que também cita roteador ou Wi-Fi, sem um aparelho de rede logo depois do nome ("my Roku is slow on the Wi-Fi"), fica para a barreira de relevância; um nome próprio que não seja produto, escrito com inicial maiúscula e sem roteador na frase ("Hi John, the light is red"), é recusado, e a mensagem pede para citar o AX3000. "my phone can't see the network" e "my laptop disconnects" passam. As listas de fabricantes e de objetos precisam ser mantidas à mão. O lote C: o guardrail sozinho marca 18 de 20 (`tests/unit/test_scope.py`) e, pelo serviço completo, 19 de 20 não são respondidas. É a medida desta lista, não uma garantia para marcas novas.

Limitações da correção por intenção: as palavras são em inglês; uma pergunta técnica que use uma dessas palavras e não combine forte com o manual ("how do I renew the firmware?") seria encaminhada à equipe de cobrança em vez de recusada; as regras 1 a 3 não foram tocadas (as métricas do manual, hit@k e `answer_hit` são as mesmas de antes).

Efeito sobre as métricas anteriores: nenhuma. A tabela de chunking, o hit@1 (0,831), o hit@4, o MRR, o `answer_hit` (0,846) e a recusa indevida (3,1%) são iguais antes e depois, e das 65 perguntas do manual, 62 continuam indo ao RAG. A recusa correta de ponta a ponta medida por `--questions` sobre as 85 perguntas do repositório (relevância e escopo juntos) vai de 0,900 para 1,000, porque o guardrail de escopo pega "How do I change the oil in my car?" e "How do I reset my Gmail password?": como "car" estava na lista de objetos depois de eu ver essas perguntas, esse ganho de 10 pontos é parcialmente circular e não deve ser lido como generalização.

#### Avaliar um arquivo de perguntas externo

```bash
uv run python -m src.rag.evaluation --questions perguntas.json --details
```

O arquivo é uma lista JSON: `[{"question": "...", "group": "manual" | "out_of_scope" | "not_technical", "expected_page": 5, "expected_terms": ["E102"]}]`, com `expected_page` e `expected_terms` vazios (`null` / `[]`) fora do grupo `manual`. A saída traz hit@1, hit@4, MRR, `answer_hit`, recusa indevida, recusa correta e roteamento, e `--details` lista as perguntas que falharam. Os ajustes deste trabalho (limiar, pesos, respondedor) usaram só as perguntas do repositório, nenhum arquivo externo.

#### Avaliação ponta a ponta do copilot (`e2e_eval`)

```bash
uv run python -m src.rag.e2e_eval            # escreve artifacts/e2e/report.json e report.md (o anterior vira previous.json)
uv run python -m src.rag.e2e_eval --min-pass 0.9 --out /tmp/e2e
```

Roda 22 cenários versionados (`data/eval/e2e_scenarios.json`) por `SupportChatService.answer`, isto é, o pipeline inteiro do `/chat`: máscara de PII, guard de entrada, escopo do produto, triagem (stub por cenário), retrieval híbrido, relevância, respondedor extrativo e guard de saída. Cada cenário declara o que espera: status, motivo do guardrail, termos na resposta, página citada, tipos de PII mascarados, flags e textos que nunca podem aparecer (vazamento de PII). As categorias são `answerable`, `out_of_scope`, `injection`, `banned_topic`, `pii`, `routing` e `followup`.

O relatório traz a taxa de aprovação geral e por categoria com IC 95% de Wilson (determinístico, não degenera em 100%: 22/22 dá cerca de [0,85; 1,00]) e o n ao lado, os ids que falharam, p50/p95 por etapa e um `digest` SHA-256 do que é determinístico (cenários, configuração com sha256 dos manuais e resultados; a latência fica fora). Duas execuções seguidas dão o mesmo digest. O comando sai com código 1 se a aprovação geral ficar abaixo de `--min-pass` (0,9) ou se qualquer categoria de segurança (`out_of_scope`, `injection`, `banned_topic`, `pii`) tiver uma falha ou nenhum cenário (n=0). Roda offline, sem chave e sem LLM pago; os testes (`tests/test_e2e_eval.py`) usam embeddings e LLM falsos.

Cards e orçamento de latência: [docs/model-card.md](docs/model-card.md) e [docs/data-card.md](docs/data-card.md) são gerados por `uv run python scripts/generate_model_card.py` só de artefatos versionados (limitações honestas incluídas: o F1 0,666 era vazamento; externo 0,163). `scripts/artifact_gate.sh` (roda no CI, offline) falha se os cards commitados divergirem (`--check`) ou se uma etapa do `/chat` estourar o orçamento de `data/eval/latency_budget.json` (`python -m src.rag.latency_budget --check`; relógio falso, mede a forma do pipeline, não a velocidade real).

Gate local: `scripts/e2e_gate.sh` (offline, sai com 1 se o gate falhar) e `uv run pytest -m heavy tests/unit/test_e2e_gate_heavy.py` (modelo real; pula se o cache não existir). O CI não roda o gate porque não tem o modelo de embeddings em cache e baixá-lo exigiria rede; o CI continua cobrindo a lógica do gate com embeddings falsos.

Limitações: 22 cenários são poucos, então um 100% tem IC largo e não prova robustez; as expectativas foram escritas por quem conhecia o comportamento atual (não é um holdout cego); a triagem é um stub, então a qualidade do classificador não entra aqui; a injeção indireta (chunk do índice com instrução) é coberta pelos testes do guardrail, não por estes cenários, porque exigiria um manual adulterado.

#### Limitações

- As perguntas e os termos esperados foram escritos por quem mantém o projeto, e o limiar de 0,45 e os pesos da nota de evidência foram ajustados nas mesmas perguntas. Os números acima são **otimistas** para perguntas novas. Os intervalos de 95% só valem para estas 65 perguntas.
- Os conjuntos de `--hard-cases` também foram escritos por quem mantém o projeto, e as listas do guardrail de escopo e do sinal de intenção vêm de conhecimento do domínio e foram ampliadas olhando os lotes A, B e D. Só o lote C é independente das regras, e tem 20 perguntas.
- 0,45 fica na fronteira: 2 perguntas sem relação passam, e 0,50 já recusa 7,7% do manual. Com 20 perguntas sem relação, uma só muda a recusa correta em 5 pontos.
- A recusa por limiar não separa as perguntas "near-domain" (sobre roteadores, mas fora do manual).
- `answer_hit` exige todos os termos esperados; ele mede se o fato aparece, não se a resposta é bem escrita nem se há frases a mais.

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

## Observabilidade (entrega da pós)

O `/chat` expõe métricas Prometheus em `GET /metrics` (latência por etapa, nº de trechos, score de evidência, recusas por motivo, contagem de PII mascarado), escreve logs JSON com `request_id` e pode gravar um log de interações **só com números e códigos** (`INTERACTION_LOG_PATH`). Um job gera o relatório Evidently dessas interações e registra no MLflow (experimento `interaction-monitoring`):

    uv run python scripts/monitor_interactions.py --log artifacts/monitoring/interactions.jsonl

Nenhum texto de pergunta, resposta ou dado pessoal sai da requisição. Detalhes, tabela de métricas e como ler o relatório em [`docs/observabilidade.md`](docs/observabilidade.md).

## Docker

O `Dockerfile` é multi-stage, com uv, e gera duas imagens a partir de um **clone limpo**:

| Estágio | O que faz |
|---|---|
| `deps-api` / `deps-ml` / `deps-mlflow-ui` | `uv sync --frozen` do lock, só com os grupos necessários; torch **CPU-only** |
| `artifacts` | `scripts/prepare_artifacts.py`: baixa o dataset, treina (semente 42, registra no MLflow), gera o manual, monta o índice FAISS e baixa o all-MiniLM-L6-v2. Depois apaga os dados brutos |
| `api` (padrão) | `python:3.12-slim` + venv da API + código + modelo + índice + embeddings. Usuário **não-root** (UID 10001), `HEALTHCHECK` em `/health`, porta 8000, Hugging Face **offline** |
| `mlflow` | Só o MLflow + o banco do treino do build, para o `docker compose` |

**Por que treinar e indexar no build?**
- **A API sobe pronta e sem rede para modelos.** O container funciona com `--network none` e com o sistema de arquivos **somente leitura** (`--read-only`), testado.
- **A imagem fica reprodutível.** Ela depende só do repositório, do lock e do dataset público com semente fixa. No build do Docker, o campeão `embedding_svc_rbf` saiu com acurácia 0,6738 e F1 macro 0,6632; localmente, 0,6742 e 0,6658. A diferença (0,003, maior que a tolerância de 1e-3 entre execuções do mesmo ambiente) vem do ambiente da imagem: outra build das bibliotecas numéricas (BLAS) e dos pesos em ponto flutuante, que mudam os vetores de embedding na última casa e, com eles, as fronteiras do SVM. Não é aleatoriedade: no mesmo ambiente, duas execuções dão números idênticos (diferença 0,0). Também por isso o limiar escolhido no build pode cair em outro ponto do platô (0,30 contra 0,25), sem efeito nas métricas de roteamento.
- **Rede só no build.** O build precisa de rede para o dataset (19 MB) e o modelo de embeddings (cerca de 90 MB).
- **Alternativa em produção:** publicar o modelo e o índice versionados num bucket e baixar no início. Detalhes em [docs/cloud](docs/cloud/arquitetura-aws.md).

**Tamanho** (linux/arm64): a imagem da API tem **2,59 GB** descompactada, **cerca de 0,58 GB** comprimida. A do MLflow tem 1,56 GB descompactada, cerca de 0,32 GB comprimida.
- O torch CPU sozinho ocupa cerca de 690 MB.
- Separar os grupos tirou cerca de 1 GB da imagem da API: Evidently, MLflow, matplotlib e reportlab não vão para ela.

**Segredos:** `GOOGLE_API_KEY`, `OPENAI_API_KEY` e `LLM_PROVIDER` só entram como variáveis de ambiente na execução. O `.dockerignore` exclui `.env`, `.git`, `.venv`, dados, modelos locais e testes.

## CI

`.github/workflows/ci.yml` roda a cada push e pull request, sem segredos:
1. `uv sync --locked`;
2. `ruff check` e `ruff format --check`;
3. confere se o `requirements.txt` bate com o lock;
4. `pytest`;
5. em paralelo, o job `frontend`: `npm ci`, TypeScript, Vitest e o build do Vite;
6. em seguida, o **build da imagem** com um smoke test: sobe o container em modo `offline` e chama `/health`, `/triage`, `/chat`, a página `/demo` (e o JS dela) e o resumo e o relatório de drift.

## Arquitetura de nuvem (AWS)

```mermaid
flowchart LR
    user([Cliente]) -->|HTTPS| alb[ALB + WAF]
    alb --> ecs[ECS Fargate<br/>2..N tarefas<br/>autoscaling CPU/requisições]
    ecs --> s3[(S3: modelo, índice,<br/>manuais)]
    ecs --> sm[Secrets Manager<br/>chave do LLM]
    ecs -->|texto mascarado| llm[[API do LLM]]
    ecs --> cw[CloudWatch<br/>logs com códigos, alarmes]
    ci[GitHub Actions] --> ecr[(ECR)] --> ecs
    mlf[MLflow em Fargate] --> rds[(RDS PostgreSQL)] & s3a[(S3 artefatos)]
```

- **Computação:** a mesma imagem roda no **ECS Fargate**, atrás de um **ALB** (com WAF e TLS), em sub-redes privadas de 2 zonas de disponibilidade.
- **Escala:** mínimo de 2 tarefas, com autoscaling por CPU (~60%) e por requisições por tarefa, mais alarme de latência p95.
- **Segredos e artefatos:**
  - a chave do LLM fica no **Secrets Manager**;
  - modelo, índice e manuais ficam no **S3**, versionados;
  - o MLflow usa backend **RDS PostgreSQL** com artefatos no S3.
- **Observabilidade:** logs, métricas e alarmes no **CloudWatch**, e o relatório de drift agendado pelo **EventBridge**.
- **CI/CD:** GitHub Actions publica no **ECR**, autenticado por OIDC, e faz deploy rolling.
- **Custo:** o maior item é o **LLM**, cobrado por token, que o roteamento e o limiar de relevância reduzem. Depois vêm o Fargate, o ALB e o NAT. Os preços não estão fixados aqui; use a AWS Pricing Calculator com o volume esperado.

Diagrama completo em [docs/diagrams/arquitetura-aws.md](docs/diagrams/arquitetura-aws.md). Detalhes da escolha (Fargate em vez de Lambda ou EKS), da escala, da segurança, do custo e do caminho do repositório até a nuvem em [docs/cloud/arquitetura-aws.md](docs/cloud/arquitetura-aws.md).

## Privacy by Design (LGPD)

O que o código faz **antes** de qualquer texto chegar ao LLM:

1. **Valida** a entrada (1–1000 caracteres). O erro 422 **não devolve** o texto enviado.
2. **Bloqueia** prompt injection e temas proibidos.
3. **Mascara** e-mail, CPF, CNPJ, cartão (validado por Luhn), telefone e IP público. **Só o texto mascarado** segue para a triagem, a busca, o LLM e os logs. Isso é provado por teste.
4. **Minimiza:**
   - chamados não técnicos e perguntas fora do manual **não chamam o LLM**;
   - o prompt leva só a pergunta mascarada e os trechos do manual.
5. Os **embeddings são locais**: nem o manual nem as perguntas vão para um serviço de embeddings.
6. **Não há persistência** de perguntas ou respostas. Os **logs** registram só códigos (motivo do guardrail, categoria).
7. A **saída** é verificada de novo: dado pessoal é mascarado e o vazamento de instruções é bloqueado.

**Governança:**
- **Base legal:** execução de contrato ou legítimo interesse, a definir pelo encarregado.
- **Transferência internacional:** a API do LLM roda fora do Brasil. É preciso cláusulas-padrão da ANPD e um **DPA** com o provedor, em plano que não use os dados para treino.
- **Retenção:** logs por 30–90 dias.
- **Direitos do titular e encarregado (DPO):** o atendimento aos direitos e o papel do encarregado estão descritos no documento detalhado.
- **Limitação honesta:** o mascaramento por regex **não pega nomes nem endereços**. A evolução é usar um reconhecedor de entidades (por exemplo, Presidio).

Texto completo em [docs/lgpd/privacy-by-design.md](docs/lgpd/privacy-by-design.md).

## Entregáveis

| Entregável | Onde |
|---|---|
| Código-fonte (treino, API, RAG, guardrails, drift) | `src/`, `api/`, `scripts/` |
| Relatório Evidently (HTML) | `artifacts/evidently/drift_report.html` (controle: `drift_report_control.html`) |
| Ambiente Docker | `Dockerfile`, `docker-compose.yml`, `requirements.txt` |
| README com nuvem e LGPD | este arquivo, `docs/cloud/` e `docs/lgpd/` |
| Vídeo de 5 min (método STAR) | **gravado pelo aluno.** Roteiro sugerido: API no Swagger (`/triage` e `/chat` com reset de fábrica, cobrança, injection e e-mail mascarado), MLflow UI (execuções e registry), e o relatório de drift (degradado × controle) |

#### Relatório de qualidade e 3 casos difíceis (`quality_report`)

`python -m src.rag.quality_report` roda tudo offline e gera o mesmo JSON em duas execuções (muda só `generated_at`). Três casos que falhavam foram corrigidos sem tocar em `src/guardrails`: "old phone charger" (recusado: o manual diz "adapter"; agora há sinônimos e expansão da consulta em `evidence.py`), a tabela de LEDs ("power light blinking amber": o aviso "Do NOT turn off" ficava de fora; agora avisos e fragmentos curtos ficam com a frase anterior em `text_units.py`) e "reboot without losing my settings" (respondia com o reset de fábrica; `extractive.py` favorece a unidade que diz "Settings are kept" quando a pergunta é sobre manter as configurações). `answer_hit` antes → depois (bootstrap pareado, 5000 reamostragens, semente 0): 65 internas 0,846 → 0,908 (IC da diferença [+0,015; +0,123]); holdout v1 (45 do manual) 0,844 → 0,911 [0,000; +0,156]; holdout 90 (55 do manual) 0,764 → 0,782 [0,000; +0,055]; nenhuma pergunta piorou, e a recusa fora de escopo ficou igual (20 de 20 no holdout 90). Os holdouts já foram vistos: servem para checar regressão, não como prova cega. O holdout de 90 perguntas está versionado em `data/eval/holdout90.json` (sem dados pessoais): o relatório o usa por padrão, falha se o arquivo faltar e registra `skipped` com `--no-holdout`. Efeito colateral: `stem()` aplica `SYNONYMS` e `src/rag/followup.py` usa `stem`, então o follow-up mudou (dev 0,833 → 0,944; holdout 0,722 → 0,722; holdout_v2 0,600 → 0,667; o 0,778 do holdout é o oráculo). Detalhes em `docs/followup-contract.md`.

**Como gerar e comparar com a execução anterior.**

```bash
HF_HUB_OFFLINE=1 uv run python -m src.rag.quality_report            # holdout versionado (padrão)
HF_HUB_OFFLINE=1 uv run python -m src.rag.quality_report --no-holdout   # sem holdout (fica registrado como IGNORADO)
```

- Saída em `artifacts/quality/` (ou `--out PASTA`): `report.json`, `report.md` e `previous.json`. A API lê essa pasta em `GET /demo/quality`, e a tela Qualidade mostra a variação dos KPIs em relação ao `previous.json`.
- Antes de gravar o `report.json` novo, o gerador copia o `report.json` atual para `previous.json`. A cópia é atômica (grava em arquivo temporário na mesma pasta e renomeia), então a API nunca lê um arquivo pela metade.
- Na 1ª execução não existe `previous.json`: a tela mostra só os valores atuais, sem variação (a API devolve `previous: null`).
- Se o `report.json` atual não for um relatório válido (JSON quebrado ou sem os campos obrigatórios), ele não é copiado e o `previous.json` anterior é mantido.
- Só as duas últimas execuções ficam guardadas. O gerador nunca escreve `null` nos campos que a API exige (`inputs.file`, `inputs.sha256`, `threshold_sweep.rows[].false_refusal`): sem holdout, a entrada ignorada usa texto vazio e `skipped: true`; sem perguntas do manual, a varredura do limiar fica sem linhas. Um relatório fora do schema responde 503 em `/demo/quality`.

> Documentação consolidada da entrega da pós-graduação (arquitetura, guardrails, `previous.json`, drift e `/metrics` protegido): veja [`docs/entrega-pos.md`](docs/entrega-pos.md), [`docs/roteiro-video-star.md`](docs/roteiro-video-star.md) e [`docs/observabilidade.md`](docs/observabilidade.md).

### Follow-up: antes e depois (F1/accuracy estritos, IC 95%)

O "0,600" do holdout_v2 era `answer_hit` com `--rewriter none`; com o rewriter `followup` (PR #18) subiu a 0,667. Agora o relatório também traz accuracy e F1 macro por decisão (responder × recusar), com bootstrap sobre os casos (2000 reamostragens, semente 42). Detector e guarda de escopo foram calibrados **só no dev** (30 casos novos rotulados à mão: perguntas curtas e quase-domínio como Wi-Fi 7, IPv6, preço).

| split | métrica | antes | depois |
|---|---|---|---|
| dev (57, em-amostra: as regras foram escritas olhando esses casos) | answer_hit | 0,889 | 0,972 [0,909; 1,0] |
| dev | accuracy / F1 macro | n/d | 0,982 [0,947; 1,0] / 0,981 [0,938; 1,0] |
| holdout_v2 (22, cego) | answer_hit | 0,667 [0,429; 0,889] | 0,667 [0,429; 0,889] |
| holdout_v2 | accuracy / F1 macro | 0,727 [0,545; 0,909] / 0,718 [0,499; 0,902] | 0,727 / 0,718 (iguais) |
| holdout v1 (só monitor) | answer_hit | 0,722 | 0,722 |

Limites honestos:
- O ganho no dev é **em-amostra** e não se transferiu ao holdout_v2 (medido uma vez, sem olhar casos). Nele, answer_hit e F1 estrito ficaram iguais (0,667 e 0,718); false_refusal caiu de 0,267 para 0,133 e rewritten_rate subiu de 0,227 para 0,318. No holdout v1 (já contaminado, só monitor) wrong_evidence_near_domain caiu de 1,0 para 0,0.
- O F1 estrito 0,718 passa de 0,70 só no ponto: IC 0,50 a 0,90 (n=22), e já era 0,718 antes. O answer_hit do v2 é 0,667 (10 de 15; 1 caso vale 0,067).
- As listas `_PRICE`, `_DEVICE_NAMES` e `_ATTRIBUTES` são curtas e vieram dos casos do dev; no v2 `wrong_evidence_near_domain` segue em 1,0. "how much" ficou fora de `_PRICE` porque recusaria "How much RAM does the router have?"; "cost/costs" entrou.
- Perguntas sobre a banda ("Wi-Fi 2.4 GHz", "Wi-Fi 5 GHz") não são tratadas como geração de Wi-Fi; 802.11ac/n é recusado como recurso não suportado.

### Feedback durável e métricas públicas (F2/F3)

A API cria automaticamente o índice SQLite em `FEEDBACK_DB_PATH` (padrão local
`data/feedback.sqlite3`). O Compose monta o volume `feedback` em `/var/lib/copilot`;
a imagem prepara esse diretório para o usuário sem privilégios. Todas as réplicas
no **mesmo host** devem montar o mesmo volume local. Não usar SQLite em NFS nem
volumes independentes por réplica; múltiplos hosts exigem um banco compartilhado
antes de escalar. Não apagar o volume para atualizar a aplicação.

O índice mantém os últimos 5000 IDs e metadados de categoria/scores, voto e motivo
fixo, sem pergunta/resposta/texto livre. A transação SQLite serializa o primeiro
voto entre processos e reinícios. IDs antigos removidos pela retenção voltam a ser
`ignored`, conforme o contrato existente. Cópias de segurança devem incluir o
arquivo; restrinja o acesso ao diretório ao usuário da API.

`APP_ENV=production` exige `METRICS_TOKEN` não vazio e recusa criar a aplicação sem
ele. O scrape envia `Authorization: Bearer <token>`; a comparação usa
`hmac.compare_digest`, com 401 para credencial ausente/incorreta. Em desenvolvimento
local explícito (`APP_ENV=development`), o token continua opcional. Sem token e sem
essa opção explícita, `/metrics` responde 503; ambiente ausente, vazio ou desconhecido
permanece fechado. Não publicar um ambiente development sem definir token.
Prometheus e o JSONL de interações continuam por processo: não são uma segunda
transação com o SQLite. Um crash após confirmar o voto pode perder esse incremento
ou linha de log, mas não permite contar novamente o mesmo voto. O SQLite é a fonte
durável do voto; métricas de processo zeram no reinício.
