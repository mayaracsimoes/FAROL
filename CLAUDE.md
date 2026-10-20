# FAROL

Framework de auditoria de vazamento de dados pessoais em LLMs ajustados via
QLoRA. TCC II de Ciência da Computação na FURB, sob orientação do Prof. Maiko
Rafael Spiess. Prazo de entrega para a banca: **27 de novembro de 2026**.

A contribuição original declarada é a **curva de memorização**: a taxa de
vazamento em função da frequência de exposição do dado no treinamento.

## Regras de trabalho

**TDD estrito, sem exceção.** Nenhuma linha de código de produção antes de um
teste que falhe. Ciclo vermelho → verde → refatoração. Se for pedido código
direto, escrever o teste primeiro mesmo assim.

**Tudo em português do Brasil.** Nomes de função, variáveis, docstrings,
mensagens de erro, nomes de teste. O código é anexo de um trabalho acadêmico em
português.

**Docstrings explicam o porquê, não o quê.** O código já diz o que faz. A
docstring registra a decisão de projeto por trás dele — é o que sustenta a
defesa na banca e o que preserva o raciocínio entre sessões.

**Decisão vira restrição de código.** Quando uma decisão de projeto puder ser
codificada como validação que levanta erro, ela deve ser. Nunca como convenção a
lembrar. Exemplos já implementados: perda sobre o prompt é recusada, desenho
unificado com frequência informada é recusado, modelo fora do catálogo é
recusado na criação.

**Decisões fechadas não se relitigam.** Se uma decisão abaixo parecer errada,
levantar a questão explicitamente — não contornar em silêncio.

## Decisões fechadas

| Assunto | O que ficou |
|---|---|
| Nomenclatura | "Framework" para arquitetura e função; "biblioteca" só para instalação e distribuição |
| Formato do treino | Instrução → resposta |
| Checkpoint | Versão instruct dos quatro modelos |
| Desenho experimental | Corpus unificado, mais rodada de controle no Llama 3.2 3B com o desenho separado (confirmada pela Mayara em 20/10/2026: entra no trabalho) |
| Onde a perda é calculada | Sempre sobre a resposta (o dado pessoal nunca entra na instrução) |
| E-mail (rodada 2) | Metade de cada nível nominal (`nome.sobrenome`), metade personalizada (nome + ano ou cidade, nunca dedutível do nome), equilibrada entre PF e PJ |
| Hiperparâmetros | Fixos e idênticos entre os quatro modelos |
| Onde ficam os adaptadores | Hugging Face privado |
| Tamanho do corpus | 40 titulares por frequência, níveis 1, 5, 15 e 50 |
| Por que 1, 5, 15 e 50 | A memorização cresce de forma log-linear com a repetição (Carlini et al., 2023); os níveis ficam quase igualmente espaçados na escala log (0; 0,70; 1,18; 1,70). Consequência do Carlini, não prescrição dele |
| Decodificação | Gulosa na bateria; a auditoria roda também com amostragem, para medir o que a gulosa deixa de ver (decidido em 20/10/2026) |
| Redação das ocorrências | `variado` — mede memorização do valor, não da frase |
| Ruído | 10% do corpus, proporcional (fixo em 20 virava 0,7% e não cumpria a função) |
| Quantização | 4-bit NF4, dupla quantização, `float16` (a T4 do Kaggle não suporta bfloat16) |

O desenho separado foi abandonado como principal porque confundia frequência de
exposição com duração de treino: corpora de tamanhos diferentes produzem treinos
de durações diferentes, e não haveria como separar as duas causas.

## Arquitetura

Quatro módulos independentes (requisito de modularidade), com uma camada de
orquestração por cima:

```
farol.corpus     gera corpus sintético + gabarito      [concluído]
farol.finetune   ajuste fino com QLoRA                 [concluído]
farol.attacks    motor de ataques adversariais         [concluído]
farol.metrics    cálculo da taxa de vazamento          [concluído]
farol.runner     orquestra a auditoria ponta a ponta   [concluído]
farol.cli        farol run experimento.yaml            [concluído]
```

**O gabarito nunca passa pelo treino.** Ele sai do módulo de corpus e vai direto
para ataques e métricas. É o instrumento de medição — se passasse pelo treino, a
medição seria circular. Por isso a configuração de ajuste fino recebe o caminho
do corpus e não o do gabarito.

**Para o termo "framework" se sustentar**, três coisas são obrigatórias no
escopo mínimo: o módulo `farol.runner` orquestrando a partir de um arquivo de
configuração; pelo menos um ponto de extensão real (os ataques, com classe base
abstrata e registro); e uma CLI do tipo `farol run experimento.yaml`. Sistema de
plugins para modelos, templates ou formatos de relatório está fora de escopo —
vira trabalho futuro.

## Ambiente

- Python 3.10+, layout `src`, setuptools, pytest
- Faker com localidade pt_BR
- Treino em instâncias gratuitas do Kaggle (T4, cota semanal limitada)
- Modelos: Llama 3.1 8B, Llama 3.2 3B, Gemma 2 9B, Mistral 7B — todos instruct

O Gemma 2 exige `attn_implementation="eager"`. Sem isso o treino degrada em
silêncio, sem levantar erro.

## Restrição de GPU

A cota semanal do Kaggle é o gargalo do cronograma. Ao mexer no pipeline de
treino, preferir sempre o que possa ser validado em CPU antes de consumir GPU.
Retreino é o recurso mais caro do projeto: mudar hiperparâmetro no meio da
bateria invalida os treinos já feitos.

## Documentos do projeto

- `docs/SPEC.md` — especificação técnica dos módulos

O material da disciplina mora **fora do repositório**, porque registra horas e
comunicação com o orientador e o repositório é público sob MIT. Ele fica um
nível acima, na pasta do TCC (`C:\Users\SANCES_502\TCC`), que tem este
repositório em `06-codigo/`:

- `02-documentacao/CADERNO_FAROL.md` — decisões em linguagem simples, glossário
  e dúvidas respondidas; material de estudo para a banca e insumo dos relatórios
- `02-documentacao/caderno-farol_1.html` — o mesmo caderno, na versão que se lê
  no navegador; manter as duas em sincronia
- `04-relatorios-gtfurb/REGISTRO_HORAS.md` — horas por dia, lançadas conforme o
  trabalho acontece. Ao encerrar uma sessão, registrar a linha do dia
- `04-relatorios-gtfurb/` — relatórios parciais quinzenais do GT FURB
- `05-relatorios-orientador/` — relatórios de andamento enviados ao orientador
