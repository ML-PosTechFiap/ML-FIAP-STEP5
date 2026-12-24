# Dataset da triagem

| Item | Valor |
|---|---|
| Fonte | Hugging Face: [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) |
| Arquivo | `dataset-tickets-multi-lang-4-20k.csv` (18,8 MB, 20.000 tickets, inglês e alemão) |
| Licença | **CC BY-NC 4.0**: uso não comercial, como este projeto acadêmico, com atribuição ao autor (Tobias Bueck) |
| Acesso | Público, sem login: `uv run python scripts/download_data.py` salva em `data/raw/` (fora do git) |
| Natureza | Sintético: e-mails de suporte gerados pelo autor, sem dados pessoais reais (segundo o dataset card) |

## Campos usados

- **Entrada:** `subject` + `body`, unidos num texto só, que é o mesmo formato que a API recebe.
- **Alvo:** `queue`, a fila ou departamento do chamado, com 10 classes.
- **Fora do modelo:** `answer` (a resposta do atendente, que seria vazamento), `type`, `priority` e `tags`.

## Pré-processamento (`src/ml/preprocessing`)

1. Só tickets em inglês (`language == "en"`): 11.923 de 20.000. O alemão ficou fora porque misturar dois idiomas num TF-IDF dilui o vocabulário, e o RAG da etapa 2 também será de um idioma só.
2. Texto: decodificação de HTML e remoção de tags. E-mails, URLs, telefones e números viram marcadores (`<email>`, `<url>`, `<phone>`, `<num>`), o que também evita dado pessoal em atributos, logs e artefatos. Em seguida, caixa baixa, só letras e números, e espaços normalizados. É a mesma função no treino e na API.
3. Remoção de textos com menos de 10 caracteres após a limpeza e de duplicados.

Resultado: **11.922 tickets** (`data/processed/tickets_en.csv`). Comprimento após a limpeza: mediana de 382 caracteres e máximo de 1.778. A API aceita até 1.000.

## Classes (após limpeza)

| Fila | Tickets | % |
|---|---:|---:|
| Technical Support | 3.412 | 28,6 |
| Product Support | 2.232 | 18,7 |
| Customer Service | 1.859 | 15,6 |
| IT Support | 1.391 | 11,7 |
| Billing and Payments | 1.301 | 10,9 |
| Returns and Exchanges | 582 | 4,9 |
| Service Outages and Maintenance | 442 | 3,7 |
| Sales and Pre-Sales | 330 | 2,8 |
| Human Resources | 205 | 1,7 |
| General Inquiry | 168 | 1,4 |

As classes são desbalanceadas (razão de cerca de 20:1). Por isso a divisão é estratificada (80/20, semente 42), os modelos lineares usam `class_weight="balanced"` e a seleção do modelo usa o **F1 macro**.

## Divisão sem vazamento (quase duplicatas)

O dataset é sintético e cheio de modelos de texto quase iguais. Na divisão aleatória 80/20, 33% do teste tinha um chamado de treino com similaridade ≥ 0,95, e foi isso que inflou o F1 macro de 0,666. A avaliação honesta usa `src/ml/training/dedup.py`:

1. **Grupos de quase duplicatas:** dois chamados são ligados se o cosseno dos embeddings (`all-MiniLM-L6-v2`) for ≥ **0,85** ou se o texto limpo tiver o mesmo hash. Cada componente conexo do grafo é um grupo.
2. **Nenhum grupo cruza treino e teste** (nem os folds da validação cruzada): `StratifiedGroupKFold`, semente 42. `leakage_check` confere isso e os testes têm um teste negativo com pares sintéticos.
3. **Regra dos grupos gigantes:** o encadeamento (A parecido com B, B com C) cria grupos enormes. Os maiores que 3% das linhas vão sempre ao treino; sem isso o grupo de 1.634 chamados ocupava 69% do teste. Resultado: 9.806 de treino e 2.116 de teste, 4.475 grupos, 2.543 isolados.
4. **Subconjunto difícil:** chamados da divisão antiga com similaridade < 0,85 ao treino (629).
5. **Conjunto externo** (`data/eval/triage_external.json`, 170 chamados escritos à parte): conferido contra todo o dataset, sem hash igual e com similaridade máxima < 0,95 (medido 0,76 contra o treino). A ausência do arquivo não quebra o treino.

### Sensibilidade ao limiar

Ajuste simples (sem calibração) dos dois modelos em cada divisão; os números absolutos diferem do relatório principal (que usa calibração e CV), vale a comparação entre linhas.

| Limiar | Grupos | Isolados | Maior grupo | Teste | F1 macro tfidf_logreg | F1 macro embedding_svc_rbf |
|---:|---:|---:|---:|---:|---:|---:|
| 0,80 | 2.599 | 1.454 | 6.621 (55,5%) | 2.651 | 0,309 | 0,302 |
| **0,85** | 4.475 | 2.543 | 1.634 (13,7%) | 2.116 | 0,308 | 0,316 |
| 0,90 | 6.810 | 4.333 | 367 (3,1%) | 2.311 | 0,284 | 0,317 |

Em 0,80 um grupo contém 55% de tudo, então o limiar é inutilizável como divisão e o teste vem do que sobra. Em todos os limiares o F1 fica em 0,28 a 0,32: a conclusão (o ganho de 0,666 era memorização de modelos de texto) não depende do limiar escolhido.
