# Re-rotulagem e re-treino (fechando o ciclo da fila de falhas)

Revisões humanas viram um **conjunto de rótulos versionado**; um comando offline re-treina o classificador de triagem com ele, compara o campeão novo com o atual e **só promove se a melhora for significativa**. Sem rede e sem chave de LLM. Código: [`src/ml/relabel/labelset.py`](../src/ml/relabel/labelset.py), [`src/ml/relabel/retrain.py`](../src/ml/relabel/retrain.py). Testes: [`tests/test_relabel_retrain.py`](../tests/test_relabel_retrain.py).

```mermaid
flowchart LR
    Q[fila de falhas<br/>reports/failure_queue.json] -->|humano rotula| L[(data/labels/relabels.jsonl<br/>versão ls1-hash)]
    L --> A[dataset + revisões]
    A --> G[grupos de quase duplicatas<br/>dedup.py]
    G --> S[um holdout por grupos]
    S --> C1[atual: rótulos originais,<br/>sem linhas novas]
    S --> C2[candidato: rótulos corrigidos<br/>+ linhas novas]
    C1 --> D{significativo?}
    C2 --> D
    D -->|sim| P[promove: arquivos do modelo<br/>+ alias champion no MLflow]
    D -->|não| K[mantém o campeão]
    D --> R[reports/relabel_retrain.json/.md<br/>+ execução no MLflow]
```

## 1. Conjunto de rótulos

A fila de falhas ([revisão de falhas](revisao-de-falhas.md)) é anônima e não traz o rótulo certo; o rótulo vem de uma pessoa.

```bash
# uma revisão avulsa (o texto passa pelo mask_pii com todos os IPs; mínimo 10 caracteres depois da máscara)
uv run python -m src.ml.relabel.labelset add --text "..." --label "IT Support" --reviewer ana
# várias revisões de grupos da fila: reviews.json = [{"group_id": "...", "label": "IT Support", "reviewer": "ana"}]
uv run python -m src.ml.relabel.labelset import --queue reports/failure_queue.json --reviews reviews.json
uv run python -m src.ml.relabel.labelset show        # versão, contagem por fila, linhas ignoradas
```

- Arquivo: `data/labels/relabels.jsonl` (JSON Lines, **só acrescenta**; a revisão mais recente de um mesmo texto vale). Fora do git e com permissão 0600: contém texto de chamado mascarado, mas mascarado não é garantidamente anônimo (nomes e endereços passam; veja os limites em [revisão de falhas](revisao-de-falhas.md)).
- Campos: `schema_version`, `id` (hash do texto mascarado), `text`, `label`, `reviewer`, `reviewed_at`, `source` (`manual` ou `failure_queue`), `source_ref`.
- O rótulo precisa ser uma das 10 filas do dataset; fila desconhecida, texto curto e revisor vazio são recusados. Linhas inválidas no arquivo são contadas e ignoradas.
- **Versão** = `ls1-` + hash de (id, rótulo) das revisões vigentes. Mesmo conteúdo, mesma versão, em qualquer ordem. Sem revisões: `ls1-empty`.
- Só grupos da fila com `question_masked` viram texto de treino (o log padrão não guarda a pergunta; veja a doc da fila). Os demais são contados como `group_without_text`.

## 2. Re-treino

```bash
uv run python -m src.ml.relabel.retrain                 # avalia e, se o critério passar, promove
uv run python -m src.ml.relabel.retrain --no-promote    # só avalia e registra
uv run python -m src.ml.relabel.retrain --no-mlflow     # sem registro no MLflow
uv run python -m src.ml.relabel.retrain --simulate-reviews 1500   # DEMO, nunca promove (abaixo)
```

1. **Junta** dataset e revisões. Revisão de um chamado que já está no dataset *corrige* o rótulo dele; qualquer outra vira linha nova.
2. **Sem revisões**: grava um relatório `skipped` (`no_reviews`) e para, sem embeddings, treino, MLflow de modelo ou promoção.
3. **Sem vazamento**: agrupa *todas* as linhas por quase duplicatas (cosseno dos embeddings ≥ 0,85 ou mesmo texto limpo, [`dedup.py`](../src/ml/training/dedup.py)) e faz **um** holdout por grupos. Uma revisão e as quase duplicatas dela caem no mesmo lado. O comando para se algum grupo ou texto cruzar treino e teste (`groups_crossing_train_test`, `texts_shared_train_test`; ambos entram no relatório).
4. **Atual** = o mesmo pipeline (`--model`, padrão `tfidf_logreg`) treinado nas linhas de treino com os **rótulos originais** e sem as linhas novas. **Candidato** = as mesmas linhas com os rótulos corrigidos mais as novas. O atual é re-treinado, e não o `joblib` em produção, porque o `joblib` pode ter visto linhas que agora são teste. Os dois passam pelo mesmo `_fit_candidate` do treino (CV em grupos, calibração, limiar de roteamento). O teste usa os rótulos corrigidos para os dois.
5. **Mede**: F1 macro com IC 95% por bootstrap **por grupo** (1.000 reamostragens, semente 42), acerto técnico x não, F1 da validação cruzada e p95 do `POST /triage` (TestClient sobre o roteador real, 300 requisições por rodada, 3 rodadas intercaladas entre os modelos, mediana dos p95).
6. **Promove** só se **todos** valerem:

| Critério | Regra |
|---|---|
| `not_simulated` | execução com revisões reais |
| `reviews_in_train` | pelo menos uma revisão ou correção no treino |
| `f1_gain_significant` | limite **inferior** do IC 95% do ganho de F1 macro (candidato − atual, bootstrap pareado por grupo: mesmos grupos sorteados para os dois) acima de 0 |
| `cv_f1_not_lower` | F1 macro da validação cruzada em grupos, **na base comum**: as previsões fora da dobra dos dois modelos, nas linhas em que ambos treinaram, contra os rótulos **corrigidos**. Candidato ≥ atual |
| `technical_accuracy_not_lower` | acerto técnico x não do candidato ≥ o do atual |
| `latency_p95_not_doubled` | p95 do `/triage` ≤ max(2 × atual, atual + 1 ms) |

O IC pareado só cobre a amostragem dos grupos de teste, **não** a variância do treino (folds, calibração). Por isso o `cv_f1_not_lower` existe (e compara as duas validações cruzadas na mesma base, com os rótulos corrigidos, não cada uma na sua): um ganho no teste que a validação cruzada não enxerga é tratado como ruído.

Promover = gravar `models/trained/triage_model.joblib` e `.json` (a versão anterior fica em `triage_model.previous.*` para voltar atrás), registrar o modelo no Model Registry com o alias `champion` e a tag `labelset_version`. O JSON do modelo ganha `relabel` (versão do conjunto, digest do relatório, revisões no treino). O candidato é treinado só nas linhas de treino, como o campeão de `train.py`. O relatório de qualidade `artifacts/quality/classifier.json` **não** é regerado: rode `src.ml.training.train` para atualizá-lo.

## 3. Relatório e MLflow

`reports/relabel_retrain.json` e `.md` (fora do git), mais **uma execução `relabel-retrain` no experimento `support-ticket-triage`** (parâmetros, métricas `f1_macro_current/candidate`, `f1_gain(_low/_high)`, `p95_ms_*`, tags `promoted`/`simulated`/`labelset_version` e os dois arquivos como artefatos). Mesmo as execuções puladas ou não promovidas ficam registradas.

**Reprodutibilidade:** semente, limiar de dedup, versão do conjunto e hash do dataset entram no relatório, e o campo `digest` cobre tudo o que é determinístico (configuração, divisão, métricas, IC). Duas execuções com os mesmos dados dão o mesmo `digest` (teste e os números abaixo). A latência é tempo de parede: fica fora do `digest`.

## 4. Resultado medido (simulação, sem revisões humanas)

Ainda **não há revisões humanas reais**: a fila de falhas trata de perguntas do copiloto e ninguém rotulou nada. Para não inventar rótulos, `--simulate-reviews N` tira N linhas do dataset (semente 42), entrega-as como "revisões" com o rótulo verdadeiro e mede o efeito de dados rotulados a mais. É uma demonstração do mecanismo, marcada `simulated: true`, que **nunca promove**.

`uv run python -m src.ml.relabel.retrain --simulate-reviews 1500` (duas execuções seguidas: mesmo `digest` `d6821b552ff967df` e mesmo IC; MLflow runs `19ad1952…` e `d0ad9696…`). Divisão: treino 9.806, teste 2.116, 0 grupos e 0 textos cruzando; 1.226 das 1.500 "revisões" caíram no treino e 274 no teste (grupos inteiros, nunca nos dois).

| | atual (8.580 linhas) | candidato (9.806 linhas) |
|---|---:|---:|
| F1 macro no teste [IC 95% por grupo] | 0,2888 [0,2524–0,3159] | 0,2635 [0,2274–0,2894] |
| F1 macro, validação cruzada em grupos | 0,2602 | 0,2664 |
| Acerto técnico x não | 0,7353 | 0,7396 |
| p95 do `/triage` (ms) | 1,833 | 1,822 |

Ganho pareado de F1 macro no teste: **−0,0254** [−0,0442; −0,0081]. Decisão: **não promover** (simulação e ganho não significativo). Leitura honesta: mais 1.226 linhas rotuladas de graça **não** melhoraram o F1 macro no teste, e a queda de 0,025 não é confirmada pela validação cruzada (na base comum: 0,2625 → 0,2665). Isso é o ruído de treino que o IC pareado não cobre (classes raras viram de lado com 12% de linhas a mais; a acurácia subiu de 0,402 para 0,407). O critério `cv_f1_not_lower` impede que um ganho espúrio igual e contrário seja promovido. Latência: igual (p95 1,8 ms nos dois).

Sem revisões (`relabels.jsonl` ausente ou vazio): `status: skipped`, `reason: no_reviews`, nenhum modelo tocado (execução registrada no MLflow).

## Limitações

- O dataset é sintético e o teto honesto é ~0,3 de F1 macro (README, "Avaliação honesta"): com poucas revisões espera-se que quase nunca haja ganho significativo, e é o comportamento desejado, não um defeito.
- Revisões reais costumam vir de chamados difíceis, não de uma amostra aleatória: o efeito delas no teste (que é uma amostra do dataset) pode ser pequeno mesmo quando ajudam em produção. O teste não mede produção.
- Rótulos humanos podem errar ou discordar; há um único revisor por revisão, sem arbitragem.
- O modelo atual é re-treinado na mesma divisão; não se compara com o `joblib` que está em produção.
- `question_masked` não é garantidamente anonimizado; trate `relabels.jsonl` como dado sensível.
- A comparação usa um único modelo (`--model`); trocar de família continua sendo o `train.py`.
