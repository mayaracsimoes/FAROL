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
