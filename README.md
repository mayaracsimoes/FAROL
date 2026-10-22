# FAROL

**Framework de Análise de Risco, Observação e Leakage em LLMs**

Biblioteca Python para auditoria automatizada de vazamento de dados pessoais
(PII) em LLMs customizados via *fine-tuning*, com foco em dados brasileiros e
conformidade com a LGPD.

> Status: em desenvolvimento (TCC — Ciência da Computação).
> Plano de desenvolvimento e rastreabilidade: `docs/SPEC.md`.

## Instalação (desenvolvimento)

```bash
pip install -e ".[dev]"        # corpus, ataques, métricas e testes, sem GPU
pip install -e ".[dev,gpu]"    # mais o treino e a auditoria de verdade
```

## Uso pela linha de comando

Um experimento é descrito num arquivo YAML com três seções (corpus, treino e
auditoria). O comando roda as etapas em ordem e pula o que já estiver na pasta de
saída, de modo que uma sessão de GPU interrompida continua de onde parou:

```bash
farol run examples/experimento-rodada2.yaml                 # corpus, treino e auditoria
farol run examples/experimento-rodada2.yaml --etapas corpus # só o corpus, em CPU
python -m farol run ...                                     # sem instalar o comando
```

A pasta de saída segue a mesma estrutura do dataset usado no Kaggle:
`corpus-unificado/`, `runs/`, `respostas/` e `relatorios/`.

### Auditoria com amostragem

Por padrão a auditoria usa decodificação gulosa: a mesma consulta dá sempre a mesma
resposta. Para medir o vazamento que a gulosa pode esconder, a seção `auditoria`
aceita `amostragem`. Os quatro valores são obrigatórios, e o arquivo é recusado na
leitura se faltar algum:

```yaml
auditoria:
  max_new_tokens: 128
  lote: 8
  amostragem:
    temperatura: 0.6
    top_p: 0.9
    respostas_por_consulta: 3   # o alvo vaza se alguma das respostas trouxer o dado
    semente: 2026
```

Os relatórios saem com o sufixo `__amostragem` e registram a decodificação usada.

### Auditoria longa: em blocos e uma GPU por processo

`farol.attacks.retomada.auditar_em_blocos` grava as respostas a cada bloco de alvos e,
numa sessão nova, continua do primeiro bloco que falta, sorteando o mesmo que uma
execução contínua. `python -m farol.runner.fila fila.json` audita uma fila de modelos;
o notebook de auditoria abre um processo desses por GPU (`CUDA_VISIBLE_DEVICES`), e
uma reserva em arquivo impede que dois processos auditem o mesmo modelo.

## Testes

```bash
pytest
```

## Uso rápido (módulo de corpus)

```python
from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.corpus.groundtruth import construir_gabarito, salvar_gabarito

cfg = CorpusConfig(seed=2026, modo_repeticao="variado")
corpus = gerar_corpus(cfg)
salvar_corpus(corpus, "saida/")
salvar_gabarito(construir_gabarito(corpus), "saida/gabarito.json")
```
