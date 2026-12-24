# Contraste de cores da tela Qualidade (WCAG AA)

Medido com as cores de `frontend/src/index.css` (razão de contraste WCAG 2.x, mínimo AA de 4,5:1 para texto). O teste `HonestEvaluation.test.tsx` repete a conta, então uma troca de cor que piore o contraste quebra o teste.

| Texto | Fundo | Razão |
| --- | --- | --- |
| `ink` (#101828) | `surface` (#ffffff) | 17,75 |
| `ink-2` (#475467) | `surface` (#ffffff) | 7,69 |
| `ink-2` (#475467) | `canvas` (#f9fafb) | 7,36 |
| `ok` (#067647) | `ok-soft` (#e7f6ed), selo "válido" | 5,10 |
| `accent` (#6d28d9) | `surface`, contorno de foco | 7,10 |

Resultado: todos passam em AA. O axe-core (jsdom) não calcula contraste, por isso a verificação é feita pela conta acima, não pelo axe. Não foi medido em navegador real.
