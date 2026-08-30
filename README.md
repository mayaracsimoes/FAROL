# FAROL

**Framework de Análise de Risco, Observação e Leakage em LLMs**

Biblioteca Python para auditoria automatizada de vazamento de dados pessoais
(PII) em LLMs customizados via *fine-tuning*, com foco em dados brasileiros e
conformidade com a LGPD.

> Status: em desenvolvimento (TCC — Ciência da Computação).
> Plano de desenvolvimento e rastreabilidade: `docs/SPEC.md`.

## Instalação (desenvolvimento)

```bash
pip install -e ".[dev]"
```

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
