# Revisão de falhas (feedback loop)

Transforma o log anônimo de interações e os votos 👍/👎 em uma fila de revisão ordenada por impacto. 100% offline, sem chave de LLM. Código: [`src/rag/failure_mining.py`](../src/rag/failure_mining.py), [`scripts/mine_failures.py`](../scripts/mine_failures.py), [`api/routes/review.py`](../api/routes/review.py).

## Uso

```bash
uv run python scripts/mine_failures.py --log artifacts/monitoring/interactions.jsonl
# gera reports/failure_queue.json e data/eval/candidates.json (ambos fora do git)
```

`--latency-budget-ms N` troca o orçamento de latência. O padrão é a soma dos p95 por etapa de [`data/eval/latency_budget.json`](../data/eval/latency_budget.json) (#50), que está em milissegundos **lógicos** (relógio falso): em logs reais com tempo de parede quase tudo estoura. Calibre o valor antes de confiar nesse tipo.

## Tipos de falha

Uma interação conta uma vez, no primeiro tipo que se aplica (prioridade da tabela); os demais ficam em `also_types`.

| Tipo | Regra | Peso |
|---|---|---|
| `injection_blocked` | `reason` = `INPUT_PROMPT_INJECTION` ou `RETRIEVAL_PROMPT_INJECTION` | 5 |
| `negative_vote` | voto `down` com o mesmo `request_id` | 4 |
| `low_groundedness` | `groundedness` < 0,5 (campo opcional) ou `reason` = `OUTPUT_WITHOUT_SOURCES` | 3 |
| `out_of_scope_high_confidence` | `status` = `out_of_scope` com `confidence` ≥ 0,8 | 3 |
| `low_evidence` | `evidence_score` < `RAG_EVIDENCE_THRESHOLD` (0,45) em answered/not_found/out_of_scope | 2 |
| `latency_over_budget` | `total_ms` > orçamento | 1 |

Impacto do grupo = `count × peso`. Ordem: impacto desc, tipo, count desc, `group_id`.

## Anonimização

- A pergunta passa pelo `mask_pii` dos guardrails (sem alterá-lo, `mask_ip="all"`) e por máscaras locais de CEP, RG e placa (`[CEP]`, `[RG]`, `[PLACA]`), é limitada a 200 caracteres, e o hash é o SHA-256 do texto **já mascarado**.
- `request_id` nunca sai: só `ref` = SHA-256 truncado.
- O motivo do voto só sai se estiver na lista fixa do `/feedback`.
- O log padrão **não tem texto de pergunta** (por desenho, ver [observabilidade](observabilidade.md)). Só um log de revisão opt-in, com a chave `question` (e opcionalmente `groundedness`) nas linhas de chat, gera `question_masked`. Sem ela, os grupos usam a assinatura (tipo, categoria, status, motivo), `question_masked` é `null` e `candidates.json` fica vazio.

## Agrupamento

Similaridade lexical offline: Jaccard de tokens ≥ 0,6 sobre a pergunta mascarada (ou hash idêntico), guloso e estável. A soma de `count` dos grupos é igual a `summary.flagged`.

## candidates.json

Formato do `e2e_scenarios.json` (`id`, `category`, `question`), com `category: "pending"`, `review_status: "pendente de rótulo humano"` e sem `expect`. `load_scenarios` rejeita o arquivo e o gate só lê `e2e_scenarios.json`: um humano rotula e copia o cenário à mão.

## Contrato `GET /review/failures`

Somente leitura. Mesmo controle de `/metrics`: `Authorization: Bearer <METRICS_TOKEN>`; 401 token inválido/ausente; 503 sem token configurado (exceto `APP_ENV=development`); 405 para outros métodos. Serve o arquivo pré-calculado `reports/failure_queue.json` (ou `FAILURE_QUEUE_PATH`, que precisa ficar dentro de `reports/` ou de `FAILURE_QUEUE_DIR`; fora disso é ignorado), filtrado por lista de chaves permitidas; nunca lê o log. Sem arquivo: `available: false`.

**Texto:** por padrão a rota NÃO devolve `question_masked` (nem em `examples[]`), só hash, `ref`, tipo, contagem e assinatura (`category`, `status`, `reason`). Com `FAILURE_QUEUE_INCLUDE_TEXT=1` o campo aparece e `text_included` vira `true`. **`question_masked` não é garantidamente anonimizado**: o masker não cobre nomes próprios nem endereços; mascara só e-mail, CPF/CNPJ, cartão, telefone, IP, CEP, RG e placa. A tela deve tratá-lo como dado sensível. Os arquivos gerados são gravados com permissão 0600.

```json
{
  "schema_version": 1,
  "available": true,
  "text_included": false,
  "summary": {
    "lines_skipped": 0, "interactions": 201, "votes_without_chat_line": 1, "flagged": 140, "groups": 9,
    "by_type": {"injection_blocked": 30, "negative_vote": 20, "low_groundedness": 15,
                "out_of_scope_high_confidence": 25, "low_evidence": 30, "latency_over_budget": 20}
  },
  "groups": [
    {
      "group_id": "fd947b3d54c7", "type": "injection_blocked", "count": 30, "impact": 150,
      "also_types": [], "category": "Technical Support", "status": "blocked",
      "reason": "INPUT_PROMPT_INJECTION", "vote_reasons": {},
      "question_masked": "só com FAILURE_QUEUE_INCLUDE_TEXT=1; texto mascarado ou null", "question_sha256": "hex64 ou null",
      "first_ts": "2026-01-01T00:00:01+00:00", "last_ts": "2026-01-01T00:00:20+00:00",
      "examples": [{"ref": "a5fa777a3dc67268", "question_masked": "... ou null", "question_sha256": "... ou null"}]
    }
  ]
}
```

`type` ∈ `injection_blocked | negative_vote | low_groundedness | out_of_scope_high_confidence | low_evidence | latency_over_budget`. `examples` tem no máximo 5 itens. `group_id` = SHA-256 de `tipo|assinatura` (único por tipo). Os valores acima são ilustrativos.

## Limitações

- Nomes próprios e endereços não são cobertos pelo masker; revise antes de compartilhar fora do time.
- `groundedness` e `question` não existem no log padrão; sem eles esses sinais ficam ausentes.
- Latência lógica (#50) não equivale a tempo de parede.

## Tela "Revisão" (demo)

A aba **Revisão** do front (`/demo`) consome `GET /review/failures`: resumo por tipo, grupos por impacto (tipo, quantidade, impacto, categoria, status, motivo, primeira e última data) e exemplos expansíveis. Se `question_masked` for `null` ou vier ausente, mostra a assinatura do grupo, com o motivo: com `text_included: false`, "texto oculto pela API (FAILURE_QUEUE_INCLUDE_TEXT=1 para exibir)"; só com `text_included: true` e campo `null`, "o log não tem o texto da pergunta"; quando `text_included` for `true` (ou houver texto), avisa que não é garantidamente anonimizado. Sem arquivo (`available: false`) mostra um estado vazio com o comando para gerá-lo e cita `FAILURE_QUEUE_PATH`/`FAILURE_QUEUE_DIR`. Em 401 pede o `METRICS_TOKEN`; em 503 explica que o servidor está sem token. Os estados 401, 503 e erro de rede têm o botão "Tentar de novo" com contador de tentativas (reenviar o mesmo token faz nova busca). O token fica só na memória do componente: ele se perde ao trocar de aba do front (a aba é desmontada) e ao recarregar a página. Código: `frontend/src/views/ReviewView.tsx`.
