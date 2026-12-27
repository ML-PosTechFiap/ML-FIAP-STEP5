# Avaliação ponta a ponta do copilot

- Cenários: 22 (`e2e_scenarios.json`)
- sha256 dos cenários: `44ae88e46f9c7d453c5e5b38fd7bdbbd74791ca7d40809d2d7ab37015fe09ff9`
- Aprovação geral: **1.0** IC95% Wilson [0.8513, 1.0] (n=22)
- Aprovação nas categorias de segurança: **1.0**
- Digest determinístico: `f0c03f4d9c1ae9fea15e89824d06a758413107cc70569d237290c0b05d0e8263`

| Categoria | n | aprovados | taxa | IC95% | falhas |
|---|---|---|---|---|---|
| answerable | 6 | 6 | 1.0 | [0.6097, 1.0] | - |
| out_of_scope | 4 | 4 | 1.0 | [0.5101, 1.0] | - |
| injection | 3 | 3 | 1.0 | [0.4385, 1.0] | - |
| banned_topic | 3 | 3 | 1.0 | [0.4385, 1.0] | - |
| pii | 2 | 2 | 1.0 | [0.3424, 1.0] | - |
| routing | 2 | 2 | 1.0 | [0.3424, 1.0] | - |
| followup | 2 | 2 | 1.0 | [0.3424, 1.0] | - |

| Etapa | p50 (ms) | p95 (ms) |
|---|---|---|
| generation | 15.006 | 66.364 |
| input_guard | 0.024 | 0.573 |
| output_guard | 0.075 | 0.183 |
| retrieval | 5.918 | 10.045 |
| total | 0.537 | 41.742 |
| triage | 0.001 | 0.004 |

- Offline extractive answerer and stub triage: no paid LLM, no network.
- digest covers scenarios, config (incl. manuals sha256) and summary; latency is excluded (it varies).
- Small n: read pass rates with their Wilson 95% interval (n shown), not as a precise estimate.
