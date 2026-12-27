# Calibração independente do limiar de relevância do RAG

**Resultado:** o limiar de produção (`RAG_EVIDENCE_THRESHOLD`, **0,45**) foi mantido. Escolhido só no conjunto de desenvolvimento (dev), o melhor limiar da grade foi o próprio 0,45; a comparação no conjunto retido (test) não mostra diferença fora do ruído.

> Nota sobre o 0,30: o 0,30 citado no histórico era o cosseno do trecho inteiro, aposentado (README, "Barreira de relevância por evidência"). A produção usa a nota de evidência da melhor frase, com padrão 0,45. É esse limiar que foi calibrado. Chunk/overlap seguem 800/150.

## Conjunto de perguntas (`data/eval/threshold_calibration.json`)

- **70 perguntas** em inglês (idioma do manual): **48 respondíveis** (2 a 4 por página do manual, com paráfrase, termos de usuário, perguntas curtas e códigos de erro) e **22 sem resposta no manual**: 11 sem relação nenhuma (`unrelated`) e 11 do domínio de roteadores que o manual não cobre (`absent`: VPN, IPv6, QoS, encaminhamento de portas, usuário padrão do admin etc.). Cada pergunta "absent" foi conferida contra o texto do manual por busca de palavras.
- **Independência:** as perguntas foram escritas a partir do índice do manual (títulos dos capítulos), sem ler os trechos indexados nem a saída do retrieval, e não repetem nenhuma pergunta de `holdout90.json` (teste automático). A página esperada foi rotulada depois, lendo o PDF. Nenhuma pergunta foi alterada depois de ver os scores.
- **Divisões:** `dev` (35) e `test` (35), por alternância determinística dentro de cada (rótulo, página, tipo). O `test` não participa da escolha.
- **Autoria:** escrito por um agente de IA (o mesmo time que escreveu o sistema) e **sem revisão humana**: o rótulo "respondível" assume uma única página correta.

## Metodologia

1. Para cada pergunta, o serviço de produção (híbrido, 800/150, top-k 4, modo offline, sem LLM pago) fornece o score bruto de evidência e a posição da página esperada.
2. Grade de limiares: 0,30 a 0,60, passo 0,05 (7 valores, para limitar o ajuste ao dev).
3. Métricas (score bruto comparado ao limiar; arredondamento só ao imprimir): recall de resposta, recall de abstenção, precisão de resposta (respondida, respondível e página esperada no top-4), precisão de abstenção, acurácia balanceada (média dos dois recalls). hit@1, hit@4 e MRR não dependem do limiar.
4. IC de 95% por bootstrap das perguntas (5.000 reamostragens, semente 42).
5. **Seleção:** maior acurácia balanceada no dev; empate vai ao valor mais próximo de 0,45.
6. **Regra de decisão (definida antes de ver o test):** o padrão só muda se o IC bootstrap pareado de (escolhido − 0,45) em acurácia balanceada no test ficar inteiramente acima de zero.

Reprodução: `HF_HUB_OFFLINE=1 uv run python -m src.rag.threshold_calibration [--details]`.

## Resultados (800/150, top-k 4)

== DEV: answerable 24, unanswerable 11
retrieval: {'hit_at_1': 0.75, 'hit_at_k': 0.958, 'mrr': 0.847}
 threshold       answer_recall      abstain_recall    answer_precision   abstain_precision   balanced_accuracy
      0.30 1.000 [1.000-1.000] 0.636 [0.333-0.909] 0.821 [0.667-0.960] 1.000 [1.000-1.000] 0.818 [0.667-0.955]
      0.35 0.958 [0.864-1.000] 0.636 [0.333-0.909] 0.852 [0.704-0.964] 0.875 [0.600-1.000] 0.797 [0.640-0.942]
      0.40 0.917 [0.792-1.000] 0.636 [0.333-0.909] 0.846 [0.692-0.963] 0.778 [0.455-1.000] 0.777 [0.609-0.925]
      0.45 0.833 [0.667-0.960] 0.909 [0.700-1.000] 0.952 [0.842-1.000] 0.714 [0.455-0.933] 0.871 [0.739-0.969]
      0.50 0.792 [0.619-0.952] 0.909 [0.700-1.000] 0.950 [0.833-1.000] 0.667 [0.417-0.909] 0.850 [0.718-0.957]
      0.55 0.625 [0.429-0.808] 0.909 [0.700-1.000] 0.938 [0.800-1.000] 0.526 [0.300-0.750] 0.767 [0.626-0.889]
      0.60 0.542 [0.333-0.737] 0.909 [0.700-1.000] 0.929 [0.769-1.000] 0.476 [0.263-0.688] 0.725 [0.589-0.850]
== TEST (held-out): answerable 24, unanswerable 11
retrieval: {'hit_at_1': 0.792, 'hit_at_k': 0.875, 'mrr': 0.833}
 threshold       answer_recall      abstain_recall    answer_precision   abstain_precision   balanced_accuracy
      0.30 0.958 [0.864-1.000] 0.727 [0.429-1.000] 0.808 [0.643-0.957] 0.889 [0.625-1.000] 0.843 [0.690-0.978]
      0.35 0.917 [0.792-1.000] 0.818 [0.556-1.000] 0.833 [0.667-0.960] 0.818 [0.556-1.000] 0.867 [0.725-0.981]
      0.40 0.917 [0.792-1.000] 0.818 [0.556-1.000] 0.833 [0.667-0.960] 0.818 [0.556-1.000] 0.867 [0.725-0.981]
      0.45 0.875 [0.727-1.000] 0.818 [0.556-1.000] 0.826 [0.654-0.960] 0.750 [0.500-1.000] 0.847 [0.701-0.964]
      0.50 0.792 [0.625-0.952] 0.818 [0.556-1.000] 0.810 [0.632-0.955] 0.643 [0.375-0.889] 0.805 [0.650-0.934]
      0.55 0.792 [0.625-0.952] 0.909 [0.700-1.000] 0.850 [0.682-1.000] 0.667 [0.429-0.900] 0.850 [0.718-0.957]
      0.60 0.625 [0.421-0.818] 0.909 [0.700-1.000] 0.938 [0.800-1.000] 0.526 [0.294-0.750] 0.767 [0.630-0.886]

Diferença pareada no test contra 0,45, todos os valores da grade (informativa; **não** usada para escolher):

```
held-out paired difference vs production, every grid value (informational, never used to choose):
  0.30: -0.004 [-0.120, +0.087]
  0.35: +0.021 [+0.000, +0.068]
  0.40: +0.021 [+0.000, +0.068]
  0.45: +0.000 [+0.000, +0.000]
  0.50: -0.042 [-0.104, +0.000]
  0.55: +0.004 [-0.087, +0.116]
  0.60: -0.080 [-0.196, +0.053]
```

## Leitura

- **Dev:** 0,45 tem a maior acurácia balanceada (0,871), à frente de 0,50 (0,850) e 0,30 (0,818); os ICs se sobrepõem bastante. Por isso a escolha no dev é 0,45 e a regra devolve "sem mudança".
- **Test:** 0,35 e 0,40 ficam +0,021 acima de 0,45 (uma pergunta em 35), com IC [0,000, +0,068]. O limite inferior encosta em zero: **não há evidência de diferença com estas 35 perguntas**. Esses valores não foram os escolhidos no dev, e escolher no test seria vazamento.
- Há uma troca real, não ruído: abaixo de 0,45 a abstenção cai (as perguntas "absent", do mesmo domínio, têm score 0,41 a 0,70 e passam); acima, perguntas respondíveis curtas ou parafraseadas são recusadas indevidamente (recall de resposta 0,79 em 0,50 e 0,63 em 0,60 no dev).
- As perguntas sem resposta mas do domínio (`absent`) não são separáveis por nenhum limiar: seus scores (0,31 a 0,70) se misturam com os das respondíveis (0,26 a 1,03). Só o texto da resposta (LLM ou verificação de groundedness) pode abstê-las. Isso já estava documentado para as perguntas near-domain.
- hit@4 no conjunto todo ficou em 0,958 (dev) e 0,875 (test): 3 perguntas respondíveis do test não trazem a página esperada no top-4, o que limita a precisão de resposta independentemente do limiar.

## Limitações

- 70 perguntas (35 por divisão, 11 sem resposta em cada): os ICs são largos, e uma pergunta vale ~0,04 a 0,09 de recall.
- Um único manual de 15 páginas, escrito pela própria equipe; conjunto escrito por IA, sem revisão humana.
- Rótulo de página única: perguntas que o manual responde em mais de uma página contam como erro de retrieval quando a outra página vem primeiro.
- Os guardrails (`src/guardrails/`) **não foram alterados**; o valor padrão em `src/config.py` também não.

## Recomendação (separada dos fatos)

Manter 0,45. Para decidir entre 0,35/0,40 e 0,45 seria preciso um conjunto maior (as diferenças observadas são de 1 pergunta). Reexecutar o comando acima ao mudar o manual, o modelo de embeddings ou o chunking.
