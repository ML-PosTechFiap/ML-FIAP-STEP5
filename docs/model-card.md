# Model card: triagem de chamados e copiloto RAG

> Gerado por `scripts/generate_model_card.py` a partir de artefatos versionados (`tests/fixtures/classifier_report.sample.json`, `tests/fixtures/quality_report.sample.json`, `data/eval/threshold_calibration.json`). Não edite à mão: `--check` falha no CI se houver divergência.
> **Proveniência:** números do relatório da execução real de 2026-12-24T06:20:48+00:00 (README, seção "Avaliação honesta"), versionados como snapshot em `tests/fixtures`; não regenerados por este PR. Relatório de qualidade do RAG: `is_sample=true`, `generated_at=2026-12-23T12:00:00+00:00`.
> Classificador: schema 1.1, seed 42.

## Uso previsto

- Triagem: sugerir a fila (`queue`) de um chamado de suporte em inglês e decidir se ele é técnico (vai ao RAG) ou não (vai a uma equipe).
- Copiloto `/chat`: responder dúvidas técnicas **apenas** com trechos do manual indexado, citando a página.
- Apoio ao atendente: a decisão final é humana; o modelo não fecha chamado nem responde ao cliente sozinho.

## Fora de escopo

- Decisões automáticas sobre pessoas, cobrança ou crédito.
- Idiomas diferentes do inglês (o treino filtra `en`) e produtos que não estão no manual.
- Perguntas de domínio vizinho (outras tecnologias de rede): o guardrail as recusa; este card só o cita.
- Uso comercial dos dados de treino (licença CC BY-NC 4.0, ver `docs/data-card.md`).

## Modelo

- Campeão: `tfidf_logreg` (calibração isotonic), escolhido só com validação cruzada agrupada do treino: development data only (grouped CV of the train split): CV F1 macro >= baseline AND CV technical-vs-non-technical accuracy >= baseline; the test splits and the external set only measure.
- Baseline: `tfidf_logreg` com F1 macro 0,2643 no mesmo teste.
- Candidatos avaliados: 7. Treino: 9806 chamados; teste: 2116.
- Roteamento: segunda classe técnica entra quando a probabilidade calibrada >= 0,20.

## Métricas com intervalo de confiança

Bootstrap por grupo de quase-duplicatas, 1000 reamostragens, seed 42.

| Avaliação | n | F1 macro | Acurácia | ECE |
|---|---|---|---|---|
| Split antigo (com vazamento de quase-duplicatas) | 2385 | 0,5411 (IC95% 0,5036 a 0,5859) | 0,5564 (IC95% 0,5250 a 0,5988) | 0,0266 (IC95% 0,0196 a 0,0541) |
| Split sem vazamento (teste) | 2116 | 0,2812 (IC95% 0,2458 a 0,3119) | 0,4149 (IC95% 0,3697 a 0,4674) | 0,0196 (IC95% 0,0147 a 0,0483) |
| Subconjunto difícil (sem vizinho >= 0,85 no treino) | 629 | 0,3077 (IC95% 0,2657 a 0,3543) | 0,4086 (IC95% 0,3712 a 0,4487) | 0,1111 (IC95% 0,0785 a 0,1479) |
| Conjunto externo escrito à mão | 170 | 0,1633 (IC95% 0,1066 a 0,2091) | 0,1941 (IC95% 0,1353 a 0,2529) | 0,1277 (IC95% 0,0823 a 0,1880) |

Acurácia técnico vs não técnico no teste: 0,7505. ECE antes/depois da calibração: 0,1772 / 0,0196.

## Limitações honestas

- **O F1 macro de 0,6658 era vazamento.** No split antigo, quase-duplicatas caíam no treino e no teste. Com o split por grupos, o mesmo modelo (`embedding_svc_rbf`) cai para 0,2568; o valor honesto é o do split sem vazamento.
- **Generalização externa fraca:** F1 macro 0,1633 (IC95% 0,1066 a 0,2091) e acurácia 0,1941 (IC95% 0,1353 a 0,2529) em 170 chamados escritos à mão (similaridade máxima com o treino 0,7618). O classificador não deve ser tratado como pronto para produção.
- Quase-duplicatas inflam o resultado: acurácia 0,9594 nos chamados com vizinho >= 0,95 no treino (33,0% do teste) contra 0,4102 nos sem vizinho próximo.
- O campeão do split antigo (`embedding_svc_rbf`) foi trocado: sim.
- Intervalos largos: poucos grupos independentes; não afirme diferença entre modelos sem teste pareado.

## Copiloto RAG (relatório ponta a ponta)

Configuração: manual `orbitlink-ax3000-user-manual.pdf`, chunk 800/150, top_k 4, limiar de evidência calibrado 0,45, embeddings `sentence-transformers/all-MiniLM-L6-v2`, respondedor `offline-extractive` (offline, sem LLM pago), 5000 reamostragens.

| Conjunto | Métrica | Valor | n | IC95% | Meta | Status |
|---|---|---|---|---|---|---|
| holdout90 | answer_hit (manual questions) | 0,7818 | 55 | 0,6727 a 0,8909 | >= 0,71 | pass |
| holdout90 | manual questions refused | 0,0545 | 55 | 0,0000 a 0,1273 | informativo | info |
| holdout90 | hit@1 | 0,7818 | 55 | 0,6727 a 0,8909 | informativo | info |
| holdout90 | hit@4 | 0,9818 | 55 | 0,9455 a 1,0000 | informativo | info |
| holdout90 | MRR | 0,8621 | 55 | n/d | informativo | info |
| holdout90 | out-of-scope answered from the manual | 0,0000 | 20 | 0,0000 a 0,0000 | == 0,00 | pass |

Conjunto interno de 65 perguntas: answer_hit 0,9077, MRR 0,8987. Holdout cego: 55 perguntas do manual, 20 fora de escopo, recusa correta 1,0000.
Limiar calibrado só no `dev` (24 respondíveis e 11 não respondíveis) e reportado no `test` (24 e 11).
Falhas registradas no relatório: 4 (motivos: answer_lacks_terms, not_as_wanted, page_not_in_top_k, refused_by_relevance).

## Riscos

- Fila errada leva o chamado à equipe errada: mantenha revisão humana.
- Respostas do RAG podem citar o trecho errado (`page_not_in_top_k`, `wrong_evidence`).
- Texto recuperado e texto do usuário são dados não confiáveis (injeção de prompt): os guardrails de injeção, PII e domínio vizinho existem e são avaliados à parte; este card apenas os cita.
