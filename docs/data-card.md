# Data card: chamados de suporte e manual

> Gerado por `scripts/generate_model_card.py` a partir de artefatos versionados. Não edite à mão.
> **Proveniência:** números do relatório da execução real de 2026-12-24T06:20:48+00:00 (README, seção "Avaliação honesta"), versionados como snapshot em `tests/fixtures`; não regenerados por este PR. Relatório de qualidade do RAG: `is_sample=true`, `generated_at=2026-12-23T12:00:00+00:00`.

## Dados

- Treino/teste: dataset público `Tobi-Bueck/customer-support-tickets` (Hugging Face), filtrado para inglês, licença **CC BY-NC 4.0** (uso não comercial com atribuição). Os dados baixados não vão para o git.
- Alvo: `queue` (10 filas); 9806 chamados de treino e 2116 de teste.
- Conjunto externo: 170 chamados escritos à mão para o projeto (CC0), 0 inválidos, 0 cópias exatas e 0 quase-cópias excluídas (limite de similaridade 0,95).
- Manual: `manuals/orbitlink-ax3000-user-manual.pdf` (sha256 `3ba2f9e1f3054f787eaa3ec645a5d6623e7efd9d55a33b47b82e60c51021d69d`).
- Avaliação do RAG: conjunto interno de 65 perguntas, holdout cego de 90 e 75 perguntas de seguimento (hashes sha256 no relatório `quality_report`).

## Split sem vazamento e grupos de quase-duplicatas

- Método: StratifiedGroupKFold over groups of near-duplicates (cosine >= threshold or same text hash).
- Limiar de deduplicação: similaridade de cosseno >= 0,85.
- Grupos: 4475 (2543 unitários); maior grupo com 1634 chamados (13,7%).
- Grupos que cruzam treino e teste: **0**.
- Split antigo: 9537 treino / 2385 teste; subconjunto difícil: 629 chamados.

| Similaridade com o treino | Chamados do teste | Parcela | Acurácia |
|---|---|---|---|
| >= 0.95 | 788 | 33,0% | 0,9594 |
| 0.85 - 0.95 | 968 | 40,6% | 0,6136 |
| < 0.85 | 629 | 26,4% | 0,4102 |

## Distribuição por fila (teste)

| Fila | Técnica | Suporte | F1 |
|---|---|---|---|
| Billing and Payments | não | 264 | 0,8367 |
| Customer Service | não | 280 | 0,1655 |
| General Inquiry | não | 21 | 0,0000 |
| Human Resources | não | 39 | 0,2553 |
| IT Support | sim | 255 | 0,1899 |
| Product Support | sim | 389 | 0,2188 |
| Returns and Exchanges | não | 95 | 0,1553 |
| Sales and Pre-Sales | não | 52 | 0,1034 |
| Service Outages and Maintenance | sim | 96 | 0,3876 |
| Technical Support | sim | 625 | 0,4992 |

## PII e LGPD

- O texto do usuário passa por mascaramento de PII (CPF, e-mail, telefone, tokens) antes do pipeline e dos logs; o conteúdo bruto não é registrado. Detalhes em `docs/lgpd/privacy-by-design.md`.
- Este card e o model card não contêm texto de chamados nem dados pessoais: só contagens e métricas (teste automatizado verifica).
- O dataset é público e sintético/anonimizado pelo autor; ainda assim, trate-o como dado não confiável.

## Limitações dos dados

- Só inglês; 2543 dos 4475 grupos são unitários, o resto é repetitivo.
- Conjunto externo pequeno (170): intervalos largos.
- Manual único (um produto): o copiloto não generaliza para outros manuais sem nova avaliação.
