# Diversificação MMR no retriever

`ManualIndex.search` pode reordenar os candidatos com MMR (Maximal Marginal Relevance, `src/rag/retrieval/mmr.py`):
`score = λ · relevância − (1 − λ) · maior similaridade com os já escolhidos` (similaridade = Jaccard de palavras, 100% offline).

## Configuração (padrão seguro: desligado)

| Variável | Padrão | Efeito |
|---|---|---|
| `RAG_MMR_LAMBDA` | vazio (desligado) | número em [0, 1]; 1 = só relevância, menor = mais diversidade |
| `RAG_MMR_FETCH_K` | 12 | candidatos considerados antes de escolher os `RAG_TOP_K` finais |

Sem `RAG_MMR_LAMBDA` o comportamento é idêntico ao anterior. O melhor chunk continua sempre em primeiro lugar.
Premissa: a relevância (score RRF ou cosseno) é não negativa; valores negativos são rejeitados (`ValueError`) ou truncados em 0 no índice.

## Avaliação antes × depois

Comando: `LLM_PROVIDER=offline uv run python -m src.rag.mmr_eval --lambdas 1.0,0.8,0.7,0.5,0.3`
(65 perguntas de `EVAL_QUESTIONS`, `top_k=4`, `fetch_k=12`, embeddings bag-of-words determinísticos, manual de demonstração gerado, 16 chunks).

| λ | hit@1 | hit@4 | MRR | redundância média |
|---|---|---|---|---|
| 1.0 (antes) | 0.585 | 0.862 | 0.697 | 0.152 |
| 0.8 | 0.585 | 0.892 | 0.709 | 0.142 |
| 0.7 | 0.585 | 0.908 | 0.713 | 0.138 |
| 0.5 | 0.585 | 0.938 | 0.723 | 0.125 |
| 0.3 | 0.585 | 0.831 | 0.685 | 0.114 |

## Limitações

- Medido com embeddings de teste, não com o MiniLM de produção: os números não são comparáveis com a tabela do README.
- Os λ foram avaliados no mesmo conjunto de 65 perguntas (sem holdout) e sem intervalo de confiança: é indício, não prova.
- Por isso o padrão continua desligado; λ=0.7 é um ponto de partida conservador. Reavaliar com o modelo de produção antes de ativar.

## Avaliação Offline com MiniLM Real (`all-MiniLM-L6-v2`, cache local)

Medição no conjunto de teste sem vazamento (`k=4`, 55 perguntas, `LLM_PROVIDER=offline`):

| Estratégia | Recall@4 | MRR | nDCG@4 |
|---|---|---|---|
| `hybrid_rrf` (produção) | 0.9818 | 0.8621 | 0.8925 |
| `hybrid_weighted` | 0.9818 | 0.8621 | 0.8925 |
| `bm25` | 0.9636 | 0.8682 | 0.8919 |
| `hybrid_rerank` | 0.9818 | 0.8515 | 0.8851 |
| `dense` | 0.9455 | 0.7621 | 0.8087 |
| `mmr` (`lambda=0.7`) | 0.9455 | 0.8500 | 0.8743 |
| `mmr` (`lambda=0.5`) | 0.8909 | 0.8197 | 0.8375 |

**Decisão:** nenhuma estratégia superou `hybrid_rrf` de forma consistente no MiniLM (`hybrid_weighted` empatou, `bm25` e `mmr` tiveram Recall@4 e nDCG@4 menores). A estratégia padrão de produção permanece `hybrid_rrf` com `mmr_lambda=None`.
