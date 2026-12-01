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
