# Privacy by Design e LGPD

Este documento descreve **o que o código faz de fato** para proteger dados pessoais e o que uma operação real ainda precisaria. Não é parecer jurídico.

## 1. Dados tratados

| Dado | Onde aparece | Contém dado pessoal? |
|---|---|---|
| Texto do chamado ou pergunta (`/triage`, `/chat`) | Requisição HTTP | **Pode conter:** o cliente escreve livremente (e-mail, CPF, telefone, nome, endereço…) |
| Dataset de treino (Hugging Face, tickets sintéticos) | `data/` (fora do git) | Não: o autor declara que é sintético, sem dados pessoais reais |
| Manual em PDF | `manuals/` | Não: documento técnico fictício |
| Modelos, índice FAISS, MLflow | `models/`, `artifacts/` | Não: derivados do dataset e do manual, não das perguntas dos usuários |

## 2. O que a aplicação faz antes de enviar qualquer coisa ao LLM

O fluxo do `/chat` (`src/rag/service.py`) aplica as proteções **nesta ordem**. O texto bruto só existe na memória da requisição:

1. **Validação** (Pydantic, `api/schemas`): texto obrigatório, de 1 a 1000 caracteres. O erro **422 não devolve o texto enviado**: o campo `input` é removido em `api/main.py`, para o dado não voltar em respostas nem cair em logs de clientes e proxies.
2. **Guardrail de entrada:** bloqueia prompt injection e temas proibidos antes de qualquer processamento.
3. **Mascaramento de dados pessoais** (`src/guardrails/pii.py`). O valor é substituído por um marcador tipado:
   - e-mail → `[EMAIL]`;
   - CPF, com ou sem pontuação → `[CPF]`;
   - CNPJ → `[CNPJ]`;
   - cartão de pagamento de 13 a 19 dígitos **que passa no algoritmo de Luhn** → `[CARTAO]`. Números de série que falham no Luhn não são mascarados, para não apagar dados técnicos;
   - telefone brasileiro ou internacional → `[TELEFONE]`;
   - **IP público** → `[IP]`. IPs privados como 192.168.50.1 são mantidos, porque fazem parte do assunto do manual.
4. **Só o texto mascarado segue adiante:**
   - classificador de triagem;
   - busca no índice;
   - prompt do LLM;
   - logs.

   Os testes provam que nem o classificador nem o LLM recebem e-mail, CPF ou telefone brutos (`tests/unit/test_rag.py::test_personal_data_never_reaches_the_llm_or_the_classifier`).
5. **Minimização no LLM.** O prompt leva só a pergunta mascarada e os trechos do manual. Também ficam fora do LLM:
   - chamados não técnicos, que são encaminhados à fila sem chamar o LLM;
   - perguntas fora do escopo do manual, recusadas pelo limiar de relevância.
6. **Guardrail de saída:** mascara dado pessoal que apareça na resposta e bloqueia resposta que vaze as instruções internas.
7. **Embeddings locais:** o modelo de embeddings (all-MiniLM-L6-v2) roda dentro do container. Nem a pergunta nem o manual vão para um serviço de embeddings de terceiros. No container, o Hugging Face roda em modo offline.

No `/triage`, que não usa LLM, a limpeza do texto (`src/ml/preprocessing/text.py`) também troca e-mails, URLs, telefones e números por marcadores antes da predição.

## 3. Registro e retenção

- **Sem persistência das perguntas.** A API não grava as perguntas, as respostas nem os textos mascarados: não há banco de dados de conversas.
- **Logs só com códigos.** A aplicação registra status, código do guardrail (`INPUT_PROMPT_INJECTION`, `RETRIEVAL_OUT_OF_SCOPE`…) e categoria prevista, nunca o texto. O log de acesso do uvicorn registra o **endereço IP do cliente (ou do proxy)**, método, caminho e status, não o corpo nem a pergunta; o IP é dado pessoal, então valem a retenção e o acesso restritos abaixo.
- **Retenção recomendada na nuvem:** logs do CloudWatch por 30–90 dias, com criptografia KMS e acesso restrito. Relatórios de drift usam métricas agregadas dos textos (tamanho, proporção de símbolos e de palavras desconhecidas), não os textos.
- **Monitoramento de drift em produção:** se for preciso guardar uma amostra para o Evidently, guardar só o texto **já mascarado**, por prazo definido (por exemplo, 30 dias), e descartar depois do relatório.

## 4. Bases legais e princípios (LGPD, Lei 13.709/2018)

- **Finalidade e adequação (art. 6º, I e II):** o texto é usado só para classificar e responder o chamado.
- **Necessidade e minimização (art. 6º, III):** mascaramento antes do LLM; o LLM só é chamado quando necessário; nada é armazenado.
- **Base legal (art. 7º):** em geral, **execução de contrato** (V), para atender o cliente que abriu o chamado, ou **legítimo interesse** (IX) para a triagem. Nesse caso, com teste de balanceamento e transparência. A base certa depende da empresa operadora e deve ser definida pelo jurídico e pelo encarregado.
- **Dados sensíveis (art. 11):** a aplicação não pede dados sensíveis (saúde, biometria, religião…). Se o cliente os escrever, o regex não os detecta, como mostra a seção 6. A orientação de UX é avisar para não informar esses dados no chamado.
- **Segurança (art. 46):** TLS; criptografia em repouso; segredos no Secrets Manager; container não-root; mínimo privilégio no IAM; guardrails.
- **Transparência (art. 9º):** o aviso de privacidade do canal de atendimento deve informar que um assistente automatizado com IA de terceiro processa o texto, já mascarado.

## 5. Terceiros e transferência internacional

- **Provedor do LLM:** Google (Gemini) ou OpenAI. A API é chamada pela internet, e o processamento pode ocorrer **fora do Brasil**. Isso é transferência internacional (art. 33). Ela precisa de um mecanismo válido: cláusulas contratuais padrão conforme a regulamentação da ANPD (Resolução CD/ANPD nº 19/2024) ou outra hipótese do art. 33.
- **Contrato e DPA com o provedor:**
  - usar a camada paga ou empresarial da API, cujos termos **não usam os dados para treinar modelos** e definem a retenção. A faixa gratuita pode ter termos diferentes, então não usar para dados reais de clientes;
  - assinar o acordo de tratamento de dados (DPA), com o provedor como **operador** e a empresa como **controladora**;
  - verificar a retenção para abuso e monitoramento, a região de processamento e os suboperadores.
- **Mitigação técnica:** o mascaramento reduz o que sai do país. Uma evolução é usar um modelo hospedado na nuvem da própria empresa, na região de São Paulo, quando disponível, ou um modelo local.

## 6. Limitações honestas

- **O mascaramento usa expressões regulares.** Ele **não detecta**:
  - nomes de pessoas;
  - endereços;
  - placas;
  - datas de nascimento;
  - números de documentos fora dos formatos acima (RG, CNH, passaporte);
  - dados sensíveis descritos em texto livre.
- PII comum é mascarada antes do guardrail de conteúdo, do classificador e do RAG; no `/triage`, o classificador também recebe apenas o texto mascarado. Os logs de bloqueio guardam somente o motivo, sem texto bruto.
- A detecção de injection é heurística, não uma barreira absoluta. Em produção, limite do corpo e rate limit devem ser configurados no AWS WAF junto ao ALB, que é o controle principal. A API também tem um limite local do `POST /chat` (`CHAT_RATE_LIMIT_PER_MINUTE`, padrão 30 por minuto e por IP), em memória e por processo: é uma camada extra para uso local e demonstração, não é compartilhada entre réplicas e não guarda o IP em disco nem a pergunta; o log da aplicação traz só o caminho e o tempo de espera (o IP aparece apenas no log de acesso do uvicorn). `X-Forwarded-For` só é considerado se `CHAT_RATE_LIMIT_TRUSTED_PROXY_HOPS` for definido, e o uvicorn roda com `--no-proxy-headers`.

  Eles chegariam ao LLM. Evoluções possíveis:
  - um reconhecedor de entidades (por exemplo, Microsoft Presidio com spaCy em português);
  - listas de padrões por documento;
  - revisão por amostragem.
- **Falsos positivos e negativos:**
  - um número de 11 dígitos pode ser tomado por CPF ou telefone, o que é aceitável: erra para o lado da proteção;
  - um cartão com dígito verificador inválido passa sem máscara.
- **Escopo:** o classificador e o RAG estão em inglês; perguntas em português passam pelos mesmos guardrails.
- **Fora do código:** este projeto acadêmico não implementa controle de acesso dos usuários finais nem fluxo de atendimento aos direitos do titular. Também não há registro de operações de tratamento (ROPA) nem RIPD (relatório de impacto). Esses itens são da operação real.

## 7. Direitos do titular e encarregado (DPO)

- **Direitos (art. 18):** acesso, correção, eliminação, portabilidade, informação sobre compartilhamento e revogação do consentimento, quando ele for a base.
  - Como a API não armazena perguntas, o pedido de eliminação de conversas é atendido por padrão.
  - Os dados do chamado ficam no sistema de atendimento da empresa, fora desta API, e lá o direito deve ser atendido.
  - O provedor do LLM precisa garantir, por contrato, a exclusão dos dados retidos.
- **Encarregado (art. 41):** a empresa operadora indica o encarregado e publica o contato no aviso de privacidade. O encarregado:
  - recebe as solicitações dos titulares e da ANPD;
  - orienta a equipe;
  - aprova o RIPD deste fluxo de IA e os contratos com o provedor do LLM;
  - acompanha incidentes, que devem ser comunicados à ANPD e aos titulares conforme o art. 48 e a regulamentação da ANPD.
