# Contrato de "pergunta de seguimento" (`/chat` com `history`)

Escopo: o que `src/rag/followup.py` deve tratar como seguimento, reescrever, deixar passar ou recusar. A reescrita é **determinística, sem LLM**. O cliente envia `history` (no máximo 3 turnos, 2000 caracteres, `{question, answer}`); nada é guardado no servidor.

## Interface proposta (avise se divergir; a avaliação chama isto)

```python
resolve(question: str, history: list[dict]) -> FollowupResolution
# FollowupResolution.question: str    texto que segue para o pipeline (a original quando standalone)
# FollowupResolution.status: "standalone" | "rewritten" | "ambiguous"
```
`ambiguous` → o `/chat` recusa (mesma resposta de "não encontrei"), sem chamar retrieval. `python -m src.rag.evaluation --followup --rewriter followup` usa `src.rag.followup.resolve`.

## Regras

1. **Pergunta completa nunca é reescrita** (`standalone`). É completa se tem tópico próprio: um termo do manual (porta, LED, firmware, WPS, E101, garantia...), um código de erro, ou verbo + objeto do produto. Pronome sozinho não a torna seguimento: «Does it support MU-MIMO?» é completa (tem «MU-MIMO»), mesmo contendo «it». Pergunta sobre outro assunto que a anterior (reset → «maximum power draw?») também é completa.
2. **É seguimento** quando é curta (até ~6 palavras de conteúdo) e/ou depende de referência: pronome sem substantivo (it, that, they, them, one), elipse («and the 2.4?», «and E102?», «what about the USB one?»), ou abertura de continuação («and...», «what about...», «and if...»), e **não** tem tópico próprio.
3. **Herança**: o seguimento herda produto/intenção/termos do **último turno com evidência**, da direita para a esquerda. Turno sem evidência (a resposta é a recusa «Não encontrei esse assunto no manual...», ou não tem `[page N]`) é pulado. Com «and the 2.4?» herda a estrutura da pergunta anterior e troca o termo («5 GHz» → «2.4 GHz»).
4. **Recusa em vez de chute** (`ambiguous`): seguimento sem nenhum turno com evidência (history vazio ou só recusas); referência plural/ordinal sem alvo claro («the other one», «the second one», «that»); frase que não é pergunta («ok, thanks»).
5. **Fora de escopo continua fora**: herdar contexto não pode dar escopo. «and the recipe for chocolate cake?», «and on the Netgear router?», «and who won the World Cup?» têm tópico próprio estranho ao manual: não herdam o produto e devem ser recusados pelo pipeline (guard de escopo / relevância). Reescrever «and on the Netgear router?» como «How do I change the Wi-Fi password on the Netgear router?» é aceitável **desde que** o guard de produto o recuse; nunca como pergunta sobre o Orbitlink.
6. **Métrica de falha grave**: uma pergunta fora de escopo ou ambígua que termina `answered` com evidência do manual (evidência errada). Meta 0% em `out_of_scope` e `ambiguous`. `near_domain` (sobre roteadores, mas fora do manual: «does it support IPv6?», «Wi-Fi 7?») é medido à parte: o guard de relevância atual não os pega (ver README, NEAR_DOMAIN_QUESTIONS), então não entra na meta de 0%.
7. A reescrita usa só texto do `history` (perguntas, e termos das respostas se precisar); PII já mascarada vale para o texto final; o resultado respeita o limite de tamanho da pergunta.

## Formato do conjunto (`data/eval/followup.json`)

`id`, `kind` (`rewrite` | `standalone` | `out_of_scope` | `near_domain` | `ambiguous`), `split` (`dev` | `holdout`), `history`, `question`, `oracle_question` (a pergunta completa equivalente; só em `rewrite`), `expected_pages`, `expected_terms`, `expect` (`answer` | `refuse`).
O `holdout` é cego: **não calibre regras nele**; use só `dev` para ajustar e rode o holdout uma vez no fim.

## Os 10 primeiros casos

| id | split | history | seguimento | reescrita esperada | evidência esperada |
|---|---|---|---|---|---|
| fu-01 | dev | «How do I factory reset the router?» | «How long does it take to restart after that?» | «How long does the router take to restart after a factory reset?» | p.10 `3 minutes` |
| fu-02 | holdout | «How do I factory reset the router?» | «And will I lose my settings?» | «Are my settings erased by a factory reset?» | p.10 `erased` |
| fu-03 | dev | «How do I change the Wi-Fi password?» | «How many characters can it have?» | «How many characters can the Wi-Fi password have?» | p.6 `63` |
| fu-04 | holdout | «How do I change the Wi-Fi password?» | «and the network name?» | «How do I change the network name (SSID)?» | p.6 `Settings > Wireless` |
| fu-05 | dev | «What does a solid amber Internet LED mean?» | «what should I do then?» | «What should I do when the Internet LED is solid amber?» | p.12 `restart the modem` |
| fu-06 | holdout | «How do I update the firmware manually?» | «How long does it take?» | «How long does a firmware update take?» | p.9 `5 minutes` |
| fu-07 | dev | «How do I update the firmware manually?» | «and what if the power goes out during it?» | «What happens if I disconnect the power during a firmware update?» | p.9 `recovery` |
| fu-08 | holdout | «What is the speed of the 5 GHz band?» | «and the 2.4?» | «What is the speed of the 2.4 GHz band?» | p.6 `574` |
| fu-09 | dev | «How do I enable the guest network?» | «How long can it stay active?» | «How long can a guest network stay active?» | p.8 `4 hours` |
| fu-10 | holdout | «How do I enable remote management?» | «Which port does it use?» | «Which port does remote management use?» | p.7 `8443` |

Teto medido com a reescrita perfeita (`--rewriter oracle`) e piso sem reescrita (`--rewriter none`) saem de `python -m src.rag.evaluation --followup`.

## Conjuntos de medição

- `dev` (27 casos): pode ser usado para ajustar regras.
- `holdout` (26 casos): era cego, mas foi visto em revisão (as falhas foram listadas por id); trate como estimativa otimista e não ajuste nele.
- `holdout_v2` (22 casos): escrito depois do ajuste, medido uma única vez com o código final, nunca usado para calibrar. É a estimativa sem vazamento.

## Efeito de `stem()` e `SYNONYMS` no reescritor (PR #18)

`src/rag/followup.py` usa `evidence.stem` para comparar as palavras de uma pergunta de seguimento com o vocabulário do
manual. Em #18, `stem()` passou a aplicar `SYNONYMS` (`charger` → `adapter`, `reboot` → `restart`), então o reescritor
mudou como efeito colateral (não foi ajuste específico de follow-up). Medido com `--rewriter followup`, antes (#17,
f5ef12b) → depois (#18):

| Split | N | antes | depois | teto (oráculo) depois |
|---|---|---|---|---|
| dev | 27 | 0,833 | 0,944 | 0,889 |
| holdout | 26 | 0,722 | **0,722** (sem mudança) | 0,778 |
| holdout_v2 | 22 | 0,600 | 0,667 | 0,933 |

Atenção: 0,778 no `holdout` é o **oráculo** (teto), não o reescritor. Evidência errada em `out_of_scope` e `ambiguous`
segue 0%. O `holdout_v2` foi medido de novo com código de resposta alterado; `holdout` e `holdout_v2` são conjuntos de
regressão, não testes cegos. `old/spare/another` só viram "different" antes de `charger/adapter`; novas entradas em
`SYNONYMS` exigem um teste negativo (`tests/unit/test_answering.py`).
