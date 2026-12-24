# Conjunto externo da triagem (`triage_external.json`)

170 chamados em inglês, 17 por fila, para medir a triagem em texto que o modelo nunca viu. As métricas do treino vêm de
uma divisão do mesmo dataset; este conjunto responde se o modelo generaliza para outro autor e outro estilo.

## Proveniência

- **Autoria:** escrito à mão, ticket por ticket, por um agente de IA de programação (Claude Code, em sessão de
  desenvolvimento), com a lista de filas e o formato do `docs/dataset.md` como única referência. Não houve pipeline de
  geração em lote, nenhuma API paga de LLM e nenhum modelo foi chamado para produzir ou parafrasear texto.
- **Sem o dataset de treino:** nenhum ticket foi copiado nem parafraseado do `Tobi-Bueck/customer-support-tickets`. Durante
  a escrita só foram vistos 10 trechos curtos do treino (um por fila) para conhecer o formato; nenhum foi usado como
  modelo. A conferência é automática (abaixo), não só declarada.
- **Sem dado pessoal:** não há e-mails, telefones, URLs, nomes de pessoas reais nem números de contas. Os números de
  caso e de pedido que aparecem são inventados e curtos.
- **Revisão:** os rótulos ainda **não** tiveram revisão humana. 30 itens (`"double_review": true`, 3 por fila) estão
  marcados para dupla revisão de rótulo pelo time de AI & Data; até lá, os resultados medidos neste conjunto são
  provisórios.

## Formato

```json
{"meta": {...}, "items": [{"id": "ext-001", "queue": "Technical Support", "subject": "...", "body": "...",
                           "style": "formal", "double_review": false}]}
```

O texto enviado ao modelo é `subject` + quebra de linha + `body` (o assunto pode ser vazio), como na API. `style`
é uma etiqueta descritiva (formal, casual, terse, angry, detailed, question, bullets); não é usada pelo modelo.

## Contagem por fila

Todas as 10 filas do treino têm 17 itens (mínimo exigido: 12; total mínimo: 150).

## Regra de rotulagem (uma só)

- **Customer Service:** pedidos para alterar dados cadastrais ou de relacionamento da conta (contato, nome da conta,
  **endereço de cobrança**), além de reclamações, escalonamento, status de caso e pesquisa de satisfação.
- **Billing and Payments:** dinheiro e documentos financeiros: cobrança, fatura, reembolso, meio de pagamento, imposto,
  preço e renovação.
- Por isso `ext-076` (troca de endereço de cobrança) e `ext-036` (troca de contato) estão ambos em Customer Service. A
  troca de endereço só é Billing se o pedido for corrigir uma fatura já emitida.
- **Service Outages and Maintenance:** o ticket precisa descrever uma queda, lentidão ou manutenção do serviço. Pedido de
  compensação por queda é ambíguo (Billing ou Outages) e ficou de fora; `ext-116` virou um relato de queda sem dúvida.

## Licença

Texto original deste projeto, dedicado ao domínio público (**CC0 1.0**). É independente da licença do dataset de
treino (CC BY-NC 4.0), do qual não contém material.

## Viés de estilo (declarado)

- **Um só autor.** Todos os textos têm a mesma "voz": frases limpas, gramaticais e bem organizadas, com poucos
  erros de digitação (só uns poucos de propósito, em estilo `terse`/`casual`). Tickets reais são mais bagunçados.
- **Tickets mais curtos e mais diretos** que os do treino, com vocabulário mais comum e sem a repetição de
  "Dear Customer Support" comum no dataset sintético. Isso pode favorecer ou punir o modelo; o sinal não é garantido.
- **O rótulo segue o sentido do nome da fila**, enquanto o rótulo do treino é ruidoso (o dataset de origem tem tickets
  de fila quase intercambiável, como Technical Support, IT Support e Product Support). A confusão entre essas filas
  deve ser esperada e não é, por si só, um defeito do modelo.
- **Cobertura:** assuntos genéricos de software como serviço, comércio e RH; sem jargão de setor.
- **Tamanho:** 17 itens por fila dão intervalos de confiança largos (cerca de ±0,2 de acurácia por fila). Use o
  conjunto para comparar com o treino em termos gerais, não para ranquear modelos próximos.

## Verificação

```bash
uv run python scripts/check_external_eval.py          # precisa de data/processed e do modelo de embeddings em cache
uv run pytest tests/unit/test_external_eval.py        # offline; EXTERNAL_EVAL_FULL=1 inclui a similaridade completa
```

O script falha (código 1) quando há menos de 150 itens, falta uma fila, algum item tem o mesmo hash de texto limpo de um
ticket de `data/processed`, ou a similaridade de cosseno com qualquer ticket de treino é >= 0,95 (embeddings locais
`all-MiniLM-L6-v2`, sem rede). **O que cada verificação garante (e o que não):**

- O gate real contra vazamento é o **script** (ou `EXTERNAL_EVAL_FULL=1` no pytest). O teste normal do repositório é
  **pulado sem `data/processed`** (que não vai para o git), como no CI; nesse caso só a estrutura do arquivo e os testes
  de lógica da verificação rodam.
- O limite de cosseno de 0,95 pega **cópia ou quase cópia**. Uma **paráfrase** fica abaixo dele e não é detectada; a
  garantia contra paráfrase vem da forma como o texto foi escrito (seção Proveniência), não do script.
- Cada item precisa de `id`, `queue` e `subject` ou `body`; um item sem campo, ou com texto vazio depois da limpeza, é um
  erro listado no relatório. São exatamente 3 itens `double_review` por fila (30 no total).

Última execução: 170 itens, 17 por fila, similaridade máxima 0,762, resultado OK.
