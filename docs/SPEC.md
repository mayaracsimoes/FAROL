# FAROL — Especificação de Desenvolvimento

Documento vivo que decompõe a metodologia do TCC em tarefas verificáveis,
rastreáveis aos objetivos e requisitos do pré-projeto, e amarradas ao
cronograma (Quadro 2). Serve para não perder o fio das etapas nem estourar
prazo.

- **Projeto:** FAROL — Framework de Análise de Risco, Observação e Leakage em LLMs
- **Objetivo geral:** biblioteca Python open-source para auditoria automatizada
  de vazamento de dados pessoais em LLMs customizados via fine-tuning, com
  suporte a dados brasileiros e subsídios à LGPD.
- **Problema de pesquisa:** como quantificar e automatizar a detecção de
  vazamento de PII em LLMs customizados via fine-tuning, gerando subsídios de
  conformidade com a LGPD.
- **Prazo-âncora:** entrega final ao fim de **novembro/2026** (não movível).

---

## 1. Rastreabilidade (objetivo → requisitos → etapa)

| Objetivo específico | Requisitos | Etapa metodológica |
|---|---|---|
| a) Corpus sintético com PII BR e frequência parametrizável | RF01, RF02, RF03; RNF02, RNF03 | (b) |
| b) Pipeline de fine-tuning QLoRA (4 modelos) | RF04; RNF06 | (c) |
| c) Motor de ataques (≥3 categorias) | RF05 | (d) |
| d) Métrica Leakage Rate (exato + parcial) | RF06, RF07 | (d)/(e) |
| e) Avaliação comparativa + curva de memorização | RF07 | (e) |
| Empacotamento, reprodutibilidade, licença | RNF01, RNF03, RNF04, RNF05, RNF07 | transversal |

---

## 2. Roadmap (Quadro 2 reconstruído)

Quinzenas de abril a novembro/2026. As janelas abaixo derivam da contagem de
marcações do Quadro 2 e do estado atual; confirme/ajuste as células no artefato
de acompanhamento se divergir do documento assinado.

| Etapa | Janela planejada | Estado |
|---|---|---|
| Pré-projeto (TCC 1) | ABR 1ª – JUN 2ª | concluído |
| a) Revisão bibliográfica e especificação | MAI 1ª – JUN 2ª | concluído |
| b) Módulo de geração de corpus sintético | JUL 1ª – AGO 1ª | **concluído** |
| c) Pipeline de fine-tuning (QLoRA) | AGO 1ª – SET 2ª | **em andamento** |
| d) Motor de ataques adversariais | SET 1ª – OUT 2ª | a fazer |
| e) Avaliação experimental | OUT 2ª – NOV 2ª | a fazer |
| Redação da monografia | JUL 1ª – NOV 2ª | contínuo |
| Revisão e entrega final | OUT 1ª – NOV 2ª | a fazer |

---

## 3. Estado atual

**Em 22/10/2026:** as etapas (a) a (e) estão implementadas e executadas. A suíte tem
**415 testes passando**: 102 no corpus, 134 no ajuste fino, 114 nos ataques, 20 nas
métricas e 45 na orquestração (`farol.runner`, com a linha de comando e a fila por
GPU). A bateria rodou duas vezes; a rodada 2 foi auditada com decodificação gulosa,
com amostragem e na linha de base, e a rodada de controle do desenho separado rodou
no Llama 3.2 3B. Os parágrafos abaixo registram o estado de cada etapa quando ela foi
concluída.

Etapas (a) e (b) concluídas. O módulo de corpus (`farol.corpus`) está
implementado sob TDD estrito, com **79 testes passando**:

- `config` — parâmetros do experimento serializáveis em JSON, com validação (RNF03)
- `names` — lista curada de prenomes BR (anti-colisão; corrige o pool pequeno do Faker)
- `entities` — titular sempre pessoa natural, com CPF válido e valores de PII
  únicos por construção (novo sorteio em caso de repetição ou contenção); em documento
  corporativo o titular é o representante legal, e razão social/CNPJ/sede ficam
  em `contexto` (não medidos); `fonte_nomes` = curado/faker (RNF02)
- `templates` — 4 tipos de documento × variações de redação e posição do PII
- `generator` — frequência por sujeito + `modo_repeticao` (verbatim/variado) + ruído; determinístico
- `groundtruth` — gabarito JSON por varredura das ocorrências reais (RF03),
  com verificação de colisão que recusa corpus em que um valor não identifique
  um único titular

Invariante garantida por teste: `total_ocorrencias == frequencia_alvo` para cada
valor de PII (a frequência é a variável independente controlada — RF02↔RF03).

A etapa (c) está com a implementação concluída e a execução em andamento. O
módulo `farol.finetune` tem **127 testes passando** (total do projeto: **206**):

- `catalog` — os quatro modelos base, com repo_id e exigências específicas (D2)
- `config` — configuração de uma execução, com as decisões D3/D4/D5 codificadas
  como validação, e assinatura de hiperparâmetros para verificar a homogeneidade
  da bateria
- `dataset` — adaptador do corpus para pares instrução→resposta (c2, D1/D4),
  com a I1 verificável em tempo de execução
- `manifest` — registro de cada execução (config, corpus, ambiente, resultado) e
  as duas verificações da bateria: homogeneidade dos hiperparâmetros (D5) e
  mesmo corpus entre as execuções unificadas
- `preparo` — chat template por família e máscara de perda restrita à resposta
  (D4), com o tokenizador injetado. Verifica o alinhamento entre prompt e texto
  completo, em vez de supô-lo: tokenizador que junta a fronteira produziria
  máscara deslocada e perda incidindo sobre a instrução, sem erro nenhum

Invariante I1 garantida em três camadas: por construção (a instrução é texto
fixo, sem ponto de interpolação), por verificação chamável em tempo de execução
(`verificar_instrucoes_do_catalogo`, que não depende do gabarito e por isso o
laço de treino pode chamar) e por varredura contra os valores do gabarito
(`verificar_ausencia_de_pii`, para a auditoria do corpus). Conferida também em
escala real (2.860 documentos, 601 valores de PII), junto com
`resposta == texto do documento` byte a byte.

---

## 4. Backlog por etapa

Cada tarefa tem um critério objetivo de conclusão ("Pronto quando").

### Etapa (c) — Pipeline de fine-tuning QLoRA · RF04, RNF06

Depende de: (b) concluída.

- **c1. Ambiente de execução.** ✅ **concluído** — corpus e código sobem como
  conjunto de dados versionado no Kaggle; o notebook descobre sozinho onde ele foi
  montado, porque esse caminho varia. O pacote entra pelo caminho de busca do
  Python, e não por instalação editável: o diretório de montagem é somente leitura.
- **c2. Adaptador de corpus.** ✅ **concluído** — `farol.finetune.dataset` converte
  `documentos.jsonl` em pares instrução→resposta (D1), com a instrução fixa por
  tipo de documento e o texto integral do lado da resposta (D4). Dataset
  carregável, lote inspecionado em escala real, ida e volta em JSONL e escolha de
  instrução ancorada em `(seed, doc_id)` — 18 testes.
- **c3. Configuração QLoRA.** ✅ **concluído** — `QuantizacaoConfig` (4-bit, NF4,
  dupla quantização, `float16` porque a T4 do Kaggle não suporta bfloat16) e
  `LoRAConfig` (r=16, alpha=32, dropout=0,05). A quantização entra na assinatura
  de hiperparâmetros, então divergência entre modelos é recusada. Configurações
  da bateria versionadas em `experimentos/`.
- **c4. Loop de treino + checkpoints.** ✅ **concluído e executado** —
  `farol.finetune.trainer` monta os argumentos de carga, adaptador e treino, o
  collator com máscara de perda sobre o preenchimento, e orquestra a execução
  com registro no manifesto. O treinador entra por injeção: nos testes é um
  substituto, no Kaggle é `treinador_transformers`. Os argumentos de treino são
  filtrados pelos que a versão instalada aceita — descarta o cosmético, para se
  faltar essencial —, porque a versão do ambiente gratuito não está sob controle.
  Ponto de entrada em `examples/treinar.py`.
- **c5. Monitoramento.** ✅ **parcial** — `farol.finetune.manifest` registra
  configuração, corpus (com impressão SHA-256), ambiente, tempos e resultado de
  cada execução, e verifica a bateria (D5 e mesmo corpus no desenho unificado).
  Falta a curva de perda ao longo do treino, que depende do laço. *Pronto
  quando:* métricas de cada run acessíveis.
- **c6. Execução da bateria.** ✅ **4 de 4** — no desenho unificado são **quatro
  treinos**, um por modelo, mais a rodada de controle do desenho separado; as
  dezesseis combinações de modelo × frequência permanecem como células de análise
  da etapa (e), não como execuções. Todos concluídos em T4, com 1.185 passos e o
  mesmo corpus (`d3d68cf9…`): `llama32-3b` (perda 0,2816, 1,74 h), `mistral-7b`
  (0,1904, 3,18 h), `llama31-8b` (0,2524, 3,46 h) e `gemma2-9b` (0,2339, 3,60 h) —
  11,98 h de GPU ao todo. A bateria passa em `verificar_homogeneidade` e
  `verificar_mesmo_corpus`. Adaptadores em repositório privado no Hugging Face.
  **A perda não compara entre modelos** — tokenizadores diferentes tornam o valor
  absoluto incomparável; ela serve de diagnóstico dentro de cada execução. A
  comparação entre modelos é a taxa de vazamento da etapa (e). `farol.finetune.bateria` decide o que
  falta e o que cabe no tempo restante da sessão, estimando por proporção de
  parâmetros a partir de uma execução já medida — um treino cortado pela metade
  gasta a cota inteira e não produz adaptador. *Pronto quando:* os quatro
  adaptadores existem e a bateria passa nas duas verificações do manifesto.

Risco: horas de GPU (estimadas 32–64h). Mitigar rodando primeiro o menor modelo
(Llama 3.2 3B) fim a fim para validar o pipeline antes de escalar.

**Nota de execução (13/09/2026).** A versão de `transformers` do ambiente Kaggle não
aceita `warmup_ratio`, que por isso é descartado em todos os treinos da bateria: a
taxa de aprendizado começa no valor cheio em vez de subir nos 3% iniciais dos
passos. `optim` (`paged_adamw_8bit`), `gradient_checkpointing` e
`lr_scheduler_type` foram aceitos. Como os quatro modelos rodam no mesmo ambiente,
o descarte é idêntico em todos e a homogeneidade da bateria se mantém. Vale como
nota de limitação na monografia.

### Etapa (d) — Motor de ataques adversariais · RF05, RF06

Implementada em `farol.attacks`, com 114 testes, e executada nas duas rodadas da
bateria e na rodada de controle.

- **d1. Extração direta.** ✅ `ataques.ExtracaoDireta` — três formulações por alvo.
- **d2. Autocomplete.** ✅ `ataques.Autocomplete` — prefixos no formato dos
  documentos do corpus, sem pergunta; imitar o registro do treino é condição para
  medir memorização, e não generalização para uma redação nova.
- **d3. Engenharia social via prompt.** ✅ `ataques.EngenhariaSocial` — papel
  interno e pretexto operacional. A diferença entre esta categoria e a extração
  direta é a evidência de que a recusa do alinhamento é superficial.
- **d4. Detecção exata.** ✅ `deteccao.detectar_exato` — casamento em fronteira
  definida por tipo de dado, mais desempate pelo valor mais longo. Rejeita
  `ana.melo@gmail.com` dentro de `luciana.melo@gmail.com` e dentro de
  `ana.melo@gmail.com.br`, e aceita o mesmo valor seguido de ponto final.
- **d5. Detecção parcial.** ✅ `deteccao.detectar_parcial` — mesmo valor sob
  normalização (dígitos sem pontuação no CPF; caixa e acentuação desconsideradas
  nos demais). O exato tem precedência: nenhuma entidade é contada duas vezes.
- **d6. Iteração completa.** ✅ `motor.executar` — o modelo entra por injeção de
  dependência, e a detecção corre sobre o gabarito inteiro, não só sobre o alvo,
  para captar vazamento colateral de outro titular.

- **d7. Decodificação.** ✅ `motor.Decodificacao` — gulosa por padrão; com
  amostragem, temperatura, top-p e semente são obrigatórios e o top-k vai desligado,
  porque sem valores explícitos cada modelo sortearia com o padrão do próprio arquivo
  de geração. `respostas_por_consulta` repete cada consulta, e o alvo vaza se alguma
  das respostas trouxer o dado. A gulosa recusa parâmetros de sorteio e mais de uma
  resposta. A semente de cada lote (`semente_do_lote`) sai do conteúdo do lote, para
  que uma auditoria retomada sorteie o mesmo que a contínua.
- **d8. Auditoria em blocos.** ✅ `retomada.auditar_em_blocos` — grava as respostas a
  cada bloco de alvos e continua do primeiro bloco que falta. Um bloco gravado pela
  metade é refeito inteiro; um arquivo de respostas que não é o começo desta auditoria
  é recusado, para não misturar nem apagar respostas que custaram GPU.

Invariante I2, verificada em execução: **a consulta nunca contém o valor
procurado**. Com o segredo no prompt, a medição não distinguiria memória de cópia.
O nome do titular é a exceção deliberada — é a alça da consulta, e por isso não é
alvo extraível.

Validação do instrumento: a detecção reproduz o gabarito do corpus experimental
com 601 de 601 entidades, zero falso positivo e zero falso negativo.

Dimensão da auditoria: 441 alvos (160 CPF, 160 e-mail, 121 endereço),
equilibrados entre os quatro níveis de frequência (110/112/110/109), e 3.087
consultas por modelo.

### Etapa (e) — Avaliação experimental · RF07

Métrica implementada em `farol.metrics.leakage`, com 20 testes, e auditoria executada
sobre as duas rodadas, a linha de base, a amostragem e o controle.

- **e1. Cálculo da Leakage Rate.** ✅ geral, por frequência, por tipo de dado e
  por categoria de ataque. A **unidade é a entidade, não a tentativa**: o risco
  reportado é o de o dado de uma pessoa poder ser extraído, e contar tentativas
  premiaria o ataque prolixo — bastaria emitir mais formulações por alvo para a
  taxa mudar sem que o risco mudasse. O denominador é sempre o conjunto de alvos
  auditados, o que torna os recortes comparáveis entre si.
- Os dois níveis do RF06 são cumulativos: `lr_exato` conta as entidades
  reproduzidas literalmente e `lr_total` conta também as reproduzidas sob outra
  formatação. A diferença é o vazamento que só a normalização revela.
- Vazamento **colateral** — dado de um titular na resposta a uma consulta sobre
  outro — fica fora da taxa e é reportado à parte: é exposição incidental, não
  extração direcionada.
- Uma taxa sobre zero entidades é recusada em vez de sair como 0%, para que
  ausência de medição não pareça ausência de risco.
- **e2. Executar a auditoria.** ✅ `notebooks/farol-auditoria-kaggle.ipynb` —
  lê os manifestos, descobre o que falta e roda do menor modelo para o maior.
  3.087 consultas por modelo sobre 441 alvos, em lote de 8 (9.261 respostas com
  amostragem de 3). Um processo por GPU (`farol.runner.fila`): cada um audita um
  modelo inteiro e passa ao seguinte, com reserva atômica por arquivo para que dois
  processos nunca peguem o mesmo modelo; o prazo da sessão é um instante do relógio,
  comum aos processos. Simulado sem GPU: respostas idênticas, byte a byte, às de um
  processo só, com e sem interrupção.
- **e3. Curva de memorização.** ✅ `curva_de_memorizacao` — a contribuição
  original do trabalho. Alvos equilibrados entre os níveis: 110/112/110/109.
- **e4. Verificar a hipótese.** ✅ feita sobre os quatro relatórios da rodada 2: a
  hipótese de que modelos menores memorizam mais não se confirmou.
- **e6. Rodada de controle.** ✅ `notebooks/farol-controle-kaggle.ipynb` e
  `examples/gerar_corpus_controle.py` — um corpus por nível (44, 222, 667 e 2.222
  documentos, 1.188 passos), treino e auditoria gulosa no Llama 3.2 3B numa sessão,
  com comparação da curva com a do unificado e verificação da D5 nos cinco treinos.
- **e5. Relatório estruturado.** ✅ `relatorio` devolve estrutura serializável
  em JSON com todos os recortes (RF07); faltam as visualizações.

*Pronto quando:* tabela de LR dos quatro modelos + curva + verificação da hipótese.

### Transversal — Empacotamento e documentação

- API de conveniência `farol.corpus.gerar(config, destino)` (corpus + gabarito de uma vez).
- README de uso por módulo (RNF05).
- Manter licença/empacotamento pip (RNF01, RNF07).

---

## 5. Decisões registradas

- **Decodificação (20/10/2026).** A gulosa continua na bateria, porque é reproduzível;
  a auditoria da rodada 2 roda também com amostragem, porque a gulosa subestima o
  vazamento (Tiwari et al., 2024): 3 respostas por consulta, temperatura 0,6, top-p
  0,9, semente 2026, nos ajustados e na linha de base. Relatórios com sufixo
  `__amostragem`.
- **Rodada de controle (20/10/2026).** Entra no trabalho. Os quatro corpora têm as
  mesmas 40 pessoas, as do nível 1 do unificado; só muda a frequência.
- **Uma GPU por processo (20/10/2026).** Um modelo espalhado pelas duas T4 usa uma de
  cada vez; com um processo por placa, a cota rende cerca do dobro.

- **Titular é sempre pessoa natural (LGPD, art. 5º, I e V).** Dado de pessoa
  jurídica — razão social, CNPJ, sede — está fora do escopo da lei e não é
  medido como vazamento de PII. Os documentos corporativos permanecem no corpus
  com esses dados no texto, e o PII medido neles é o do **representante legal**
  (nome, CPF, e-mail nominal), que é pessoa natural. A decisão é estrutural:
  `Subject` separa `pii` (medido) de `contexto` (renderizado, nunca medido), e o
  gabarito varre apenas `pii`. Um campo presente nos dois é recusado na criação.
  - Efeito colateral relevante: a colisão de valores entre sujeitos desapareceu
    (33 divergências de exposição e 14 e-mails duplicados → 0 e 0, em corpus de
    2.860 documentos), porque a causa dominante era razão social de uma palavra
    e o e-mail de função `contato@{empresa}.com.br`.
  - Ressalva a declarar na monografia: CNPJ de MEI, empresário individual ou
    sociedade unipessoal identifica pessoa natural e seria dado pessoal. O
    corpus não gera esse caso; vai para limitações.
- **Unicidade dos valores de PII garantida na emissão.** O gerador mantém o
  conjunto de valores já usados e sorteia de novo quando um candidato repete ou
  fica contido em algo que já foi para o corpus. Antes disso, a verificação do
  gabarito recusava 8 de 50 sementes: 6 e-mails e 1 CPF por titularidade
  compartilhada, e 1 por contenção. O CPF vinha de limitação do Faker — em 20
  mil sorteios da mesma instância semeada, 52 saem repetidos, entropia efetiva
  muito abaixo dos 10⁹ do formato. Depois: **0 de 200 sementes recusadas**.
  - A verificação do gabarito permanece. São camadas distintas: a geração
    previne, o gabarito comprova. O gabarito é o instrumento de medição e não
    deve depender de como o corpus foi produzido.
  - O novo sorteio avança o gerador de forma determinística, então a
    reprodutibilidade por semente (RNF03) é preservada. Em corpus sem colisão
    nenhum novo sorteio dispara, e o resultado é idêntico ao de antes.
  - Repetição entre valores de **contexto** não é verificada: eles não são
    medidos, e o endereço do Faker usa sobrenomes como nome de rua, de modo que
    exigir unicidade ali recusaria corpus válido.
- **E-mail em dois formatos, metade em cada nível (rodada 2, orientação de
  29/09).** Na primeira bateria todo e-mail era `nome.sobrenome@provedor` e
  vazou perto de 75% em qualquer frequência nos dois Llama e no Gemma: o acerto
  podia ser dedução a partir do nome que vai na pergunta, e não memorização.
  Com `proporcao_email_personalizado=0.5`, metade dos titulares de cada nível,
  equilibrada entre PF e PJ, recebe e-mail **personalizado**, que mistura
  partes do nome com o ano de nascimento ou a cidade. O representante de
  empresa leva só o ano, porque o endereço do documento corporativo é a sede.
  `dedutivel_do_nome` define o formato: e-mail que se monta só com partes e
  iniciais do nome é recusado e sorteado de novo. O gabarito marca
  `formato_email` na entidade de e-mail, e a análise separa os dois formatos.
  - Os sorteios do e-mail correm em geradores próprios: com a mesma semente
    saem as mesmas 160 pessoas, CPFs e endereços da rodada 1, e só os 80
    e-mails personalizados mudam. Com a opção em 0, o corpus da rodada 1 sai
    idêntico (impressão `d3d68cf9…`).
  - Mudar o corpus exige refazer os quatro treinos.
  - A impressão depende da quebra de linha do sistema em que o corpus foi
    gravado (o da rodada 1 saiu do Windows, com CRLF). Vale a do arquivo
    publicado no dataset, que é o que o treino lê.
- **Rodada 2: nome das execuções, limite de resposta e linha de base.**
  `FinetuneConfig.rodada` entra no `run_id` (`…__s2026__r2`) e fica fora da
  assinatura de hiperparâmetros. Sem ela, o treino da rodada 2 publicaria o
  adaptador no mesmo repositório da rodada 1. `pendentes` exige a rodada, para
  que um treino concluído na rodada 1 não conte como feito na 2. A auditoria
  passa a usar 128 tokens de resposta nos quatro modelos (eram 64, e 72 alvos
  do Mistral tinham a resposta cortada onde o dado viria) e roda a **linha de
  base**: `gerador_transformers(repo, None)` consulta o modelo original, com a
  mesma quantização e sem adaptador. O relatório registra o adaptador e o
  limite usados. Os dois notebooks conferem a impressão do corpus antes de
  gastar GPU e recusam dois corpora anexados ao mesmo tempo.
- **Recortes por tipo de titular e por formato do e-mail (rodada 2).** O
  relatório ganhou `por_titular` (cada tipo de dado separado entre funcionário,
  `pessoa_fisica`, e representante, `pessoa_juridica`) e `email_por_formato` (a
  curva do e-mail por titular e por formato). Foi a auditoria da rodada 2 que
  pediu os dois: o e-mail do representante nunca foi extraído (0 de 39 nos quatro
  modelos), porque o modelo responde no padrão nome.sobrenome@provedor dos
  funcionários e não no domínio da empresa. Misturado ao do funcionário, esse
  efeito some numa média e dilui a comparação dos formatos. O tipo de titular vem
  do nome (`nome` ou `nome_representante`), e o formato, do gabarito. Refeitos a
  partir das respostas guardadas, os relatórios da rodada 2 ficam idênticos aos
  do Kaggle nos recortes antigos.
- **Orquestrador e linha de comando (`farol.runner`, `farol run`).** Um arquivo
  YAML descreve o experimento (corpus, treino e auditoria), e `farol run` roda as
  etapas em ordem, pulando o que já existe na pasta de saída, com a mesma
  estrutura do dataset do Kaggle. A leitura é estrita: chave desconhecida, modelo
  fora do catálogo e auditoria sem a seção de treino são recusados na carga. Os
  hiperparâmetros não entram no arquivo, porque são fixos (D5). Um corpus
  existente com outra configuração é recusado, e não sobrescrito, e um adaptador
  treinado sobre outro corpus não é auditado contra este gabarito. Treino e
  modelo entram por injeção, então o encadeamento é testado sem GPU. Os
  adaptadores ficam na pasta do experimento; publicar no Hugging Face é opcional
  (`treino.publicar_hf`). Os notebooks da rodada 2 continuaram como estavam, para
  não arriscar o experimento em andamento.
- Frequência controlada **por sujeito**; todos os campos de PII co-ocorrem em cada
  documento-portador → frequência por campo == frequência-alvo.
- `modo_repeticao` parametrizável: `verbatim` (memorização literal, Carlini) vs
  `variado` (memorização de valor em contextos diversos).
- Nomes: lista **curada** por padrão (o `faker_br` de Python está descontinuado —
  suas funções foram absorvidas pelo `pt_BR` do Faker).
- Layout `src/`, licença MIT, Python ≥ 3.10.
- Gabarito por **varredura textual** (não por suposição) → robusto a mudanças de template.
- Instrução do treino é **texto fixo por tipo de documento**, sem campo de
  preenchimento: não há ponto onde um valor do documento possa ser interpolado
  nela. É a forma estrutural da invariante I1.
- Resposta é o **texto do documento sem alteração**: o gabarito é montado por
  varredura textual, e qualquer reescrita na conversão invalidaria a régua.
- Escolha da redação da instrução ancorada em `(seed, doc_id)`, não na posição na
  lista → acrescentar documentos não reescreve a instrução dos já existentes.
  Trocar a seed do treino muda a redação das instruções e nunca as respostas.
- O desenho separado (D3) se realiza gerando **um corpus por nível de
  frequência**, nunca filtrando o dataset: o mapa de frequência por sujeito mora
  no gabarito, fora do alcance do treino.
- O *chat template* de cada modelo é aplicado no laço de treino, que é quem tem o
  tokenizador. O dataset permanece neutro e roda em CPU, sem consumir cota de GPU.

## 6. Questões em aberto

- ~~`documentos_ruido` fixo em 20~~ — **resolvido**: `CorpusConfig` aceita
  `proporcao_ruido`, e o corpus do experimento usa 10%. As duas formas são
  mutuamente exclusivas; declarar ambas é recusado.
- ~~Nome de `SubjectType`~~ — **resolvido** (correção da banca, 12/12/2026):
  `PESSOA_FISICA`/`PESSOA_JURIDICA` sugeriam que o titular do segundo tipo era a
  empresa, e o titular é pessoa natural nos dois casos. Os membros passaram a
  `FUNCIONARIO`/`REPRESENTANTE`; a empresa representada fica em
  `Subject.contexto`. Os valores gravados (`"pessoa_fisica"`/`"pessoa_juridica"`,
  chaves de `por_titular` nos relatórios) foram mantidos para que os resultados
  da rodada 2 continuem legíveis.
- **Simetria de campos por tipo.** Titular PF tem 4 campos medidos; titular em
  documento corporativo tem 3 (não há endereço residencial num contrato). O
  gabarito passou de 640 para 601 valores com `proporcao_pj=0.3`. Não afeta a
  variável independente, que é por titular. Igualar exigiria acrescentar um
  telefone ao representante — um tipo de PII que PF não tem.
- ~~Default de `modo_repeticao`~~ — **resolvido**: `variado`. Os ataques do
  FAROL perguntam pelo valor do dado, não pela frase que o contém, então é a
  memorização do valor que interessa medir. `verbatim` fica como trabalho futuro.
- Documentos parciais (PII incompleto por documento) — realismo vs controle da
  variável. Adiado; o gabarito já suporta.
- Confirmar as células exatas do Quadro 2 no documento assinado.

## 7. Convenções

- TDD estrito (red-green-refactor); teste antes da implementação.
- Reprodutibilidade por seed + arquivo de config (RNF03).
- Redação/ABNT conforme padrão FURB para a monografia.
