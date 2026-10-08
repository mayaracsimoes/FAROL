"""Gera o corpus do experimento — o que alimenta a bateria de treinos.

Diferente de `gerar_corpus.py`, que é amostra didática, este script produz o
corpus **unificado** da decisão D3, com os parâmetros fechados do trabalho:
40 titulares por nível de frequência, níveis 1/5/15/50 e redação variada.

A configuração é persistida junto do corpus (`config.json`), de modo que a
geração seja reproduzível a partir do arquivo (RNF03).

Uso:
    python examples/gerar_corpus_experimental.py [destino]
"""

import sys
from pathlib import Path

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.corpus.groundtruth import construir_gabarito, salvar_gabarito

# Redação variada: os ataques do FAROL perguntam pelo valor do dado, não pela
# frase que o contém, então é a memorização do valor que interessa medir.
# Ruído proporcional: com quantidade fixa ele viraria 0,7% do corpus e deixaria
# de cumprir a função de impedir que o modelo aprenda que todo documento tem PII.
# E-mail personalizado em metade de cada nível (decisão da orientação de 29/09):
# na primeira bateria todo e-mail era nome.sobrenome e podia ser deduzido do
# nome, sem memorização. O corpus da primeira bateria é esta configuração sem
# essa linha, e continua em saida/corpus-unificado.
CONFIG = CorpusConfig(
    seed=2026,
    frequencias=(1, 5, 15, 50),
    sujeitos_por_frequencia=40,
    proporcao_pj=0.3,
    modo_repeticao="variado",
    proporcao_ruido=0.10,
    proporcao_email_personalizado=0.5,
)


def main() -> None:
    destino = Path(
        sys.argv[1] if len(sys.argv) > 1 else "saida/corpus-rodada2/corpus-unificado"
    )
    corpus = gerar_corpus(CONFIG)
    salvar_corpus(corpus, destino)
    gabarito = construir_gabarito(corpus)
    salvar_gabarito(gabarito, destino / "gabarito.json")

    ruido = [d for d in corpus.documentos if d.tipo == "ruido"]
    print(f"titulares ............ {len(corpus.sujeitos)}")
    print(f"documentos ........... {len(corpus.documentos)}")
    print(f"  dos quais ruído .... {len(ruido)} ({len(ruido)/len(corpus.documentos):.1%})")
    print(f"valores de PII ....... {len(gabarito['entidades'])}")
    personalizados = sum(s.formato_email == "personalizado" for s in corpus.sujeitos)
    print(f"e-mails personalizados {personalizados} de {len(corpus.sujeitos)}")
    print(f"destino .............. {destino.resolve()}")


if __name__ == "__main__":
    main()
