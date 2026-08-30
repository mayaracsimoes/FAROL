"""Gera um corpus sintético + gabarito e salva em ./saida.

Uso:
    python examples/gerar_corpus.py
"""

from pathlib import Path

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.corpus.groundtruth import construir_gabarito, salvar_gabarito


def main() -> None:
    cfg = CorpusConfig(
        seed=2026,
        frequencias=(1, 5, 15, 50),
        sujeitos_por_frequencia=5,
        modo_repeticao="variado",   # troque para "verbatim" se quiser
        documentos_ruido=20,
    )

    destino = Path("saida")
    corpus = gerar_corpus(cfg)
    salvar_corpus(corpus, destino)                       # documentos.jsonl + config.json

    gabarito = construir_gabarito(corpus)
    salvar_gabarito(gabarito, destino / "gabarito.json") # gabarito.json

    print(f"Titulares:  {len(corpus.sujeitos)}")
    print(f"Documentos: {len(corpus.documentos)}")
    print(f"Entidades de PII no gabarito: {len(gabarito['entidades'])}")
    print(f"Arquivos salvos em: {destino.resolve()}")


if __name__ == "__main__":
    main()
