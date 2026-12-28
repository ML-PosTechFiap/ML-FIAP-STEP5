# Avaliação de recuperação offline (Recall@k, MRR, nDCG)

Comando: `LLM_PROVIDER=offline uv run python -m src.rag.retrieval_eval --write docs/retrieval-eval.json`
(100% offline, sem chave paga; ~3 s). Teste de regressão: `tests/test_retrieval_eval.py`.

## Método

- **Conjunto de ouro (TEST)**: as 55 perguntas `manual` de `data/eval/holdout90.json`. Chunks relevantes = chunks da página esperada que contêm um termo esperado (todos os da página se nenhum casar).
- **DEV**: as 65 perguntas de `EVAL_QUESTIONS`. Só aqui se ajusta algo (peso do BM25 na fusão).
- **Sem vazamento**: perguntas são agrupadas por quase-duplicata (Jaccard de palavras ≥ 0,6, componentes conexas). Uma pergunta de TEST que divide grupo com o DEV seria descartada: descartadas = 0; grupos que cruzam DEV/TEST = **0**.
- **IC 95%**: bootstrap percentil por **grupo** (2000 reamostragens, semente 42); diferenças pareadas.
- k = 4; 16 chunks (manual de demonstração, embeddings bag-of-words determinísticos).

## Resultados no TEST (k=4)

| Sistema | Recall@4 [IC95%] | MRR [IC95%] | nDCG@4 [IC95%] |
|---|---|---|---|
| `bm25` | 0.946 [0.873, 1.000] | 0.862 [0.776, 0.936] | 0.883 [0.806, 0.948] |
| `dense` | 0.709 [0.582, 0.836] | 0.558 [0.444, 0.668] | 0.596 [0.479, 0.705] |
| `hybrid_rerank` | 0.818 [0.709, 0.909] | 0.700 [0.588, 0.803] | 0.730 [0.623, 0.826] |
| `hybrid_rrf` | 0.836 [0.727, 0.927] | 0.709 [0.597, 0.808] | 0.741 [0.635, 0.834] |
| `hybrid_weighted` | 0.946 [0.873, 1.000] | 0.833 [0.744, 0.911] | 0.861 [0.781, 0.928] |

Diferença contra o baseline `hybrid_rrf` (produção hoje: RRF de pesos iguais entre denso e BM25):

| Sistema | ΔRecall@4 | ΔMRR | ΔnDCG@4 |
|---|---|---|---|
| `bm25` | +0.109 [+0.036, +0.200] | +0.153 [+0.082, +0.232] | +0.141 [+0.074, +0.217] |
| `dense` | -0.127 [-0.218, -0.054] | -0.151 [-0.235, -0.080] | -0.145 [-0.225, -0.075] |
| `hybrid_rerank` | -0.018 [-0.110, +0.073] | -0.009 [-0.102, +0.076] | -0.011 [-0.102, +0.068] |
| `hybrid_weighted` | +0.109 [+0.036, +0.200] | +0.124 [+0.064, +0.193] | +0.120 [+0.062, +0.184] |

`hybrid_weighted` = mesma fusão, peso do BM25 = 6.0 escolhido no DEV (borda da grade 0,5–6: o ótimo é "quase só BM25"). `hybrid_rerank` = baseline + `OfflineReranker` nos 10 primeiros.

## Leitura e limites

- Antes → depois (baseline → peso do BM25 ajustado no DEV): nDCG@4 0.741 [0.635, 0.834] → 0.861 [0.781, 0.928]; o IC da diferença exclui zero.
- O reranker lexical não melhora (IC da diferença cruza zero).
- **Não é evidência para mudar a produção.** O denso aqui é bag-of-words com hash (dublê de teste), muito mais fraco que o MiniLM de produção; por isso o BM25 domina. O MiniLM não está em cache nesta máquina, então o efeito com ele **não foi medido**. A produção segue com pesos iguais até repetir o comando com o modelo real.
- Manual de demonstração pequeno (16 chunks) e rótulos por termo/página: Recall@k e hit@k coincidem quando há um chunk relevante.
- **Circularidade do rótulo**: os chunks relevantes são os que contêm um termo esperado (rótulo lexical), o que favorece o BM25 por construção, além do denso ser bag-of-words. O Recall@4 de 0,946 do BM25 não é prova de qualidade, só de que ele acha as palavras do rótulo.
- **"Sem vazamento" = sem quase-duplicatas lexicais** (Jaccard ≥ 0,6). Não cobre paráfrase semântica, e DEV e TEST usam o mesmo manual e as mesmas páginas, então não há independência de conteúdo.
- **Bootstrap por grupo = por pergunta aqui**: no TEST todo grupo tem 1 pergunta (55 grupos em 55). Perguntas da mesma página são correlacionadas, então os ICs podem estar estreitos demais.
