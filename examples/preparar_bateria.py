"""Prepara as configurações da bateria de treinos e confere a homogeneidade.

Gera um arquivo de configuração por modelo (desenho unificado, D3) e verifica,
antes de qualquer GPU ser consumida, que os quatro treinos vão rodar com
hiperparâmetros idênticos (D5) e sobre o mesmo corpus.

Uso:
    python examples/preparar_bateria.py [corpus_dir] [destino]
"""

import sys
from pathlib import Path

from farol.finetune.catalog import modelos
from farol.finetune.config import FinetuneConfig
from farol.finetune.dataset import dataset_da_configuracao
from farol.finetune.manifest import (
    iniciar, verificar_homogeneidade, verificar_mesmo_corpus,
)

SEED = 2026
# Rodada 2: os mesmos quatro treinos sobre o corpus com e-mail personalizado. A
# rodada 1 é esta configuração com RODADA = 1 e o corpus saida/corpus-unificado.
RODADA = 2


def main() -> None:
    corpus = Path(
        sys.argv[1] if len(sys.argv) > 1 else "saida/corpus-rodada2/corpus-unificado"
    )
    destino = Path(sys.argv[2] if len(sys.argv) > 2 else "experimentos")
    destino.mkdir(parents=True, exist_ok=True)

    configs, manifestos = [], []
    for m in modelos():
        c = FinetuneConfig(
            modelo_id=m.id, corpus_dir=str(corpus), seed=SEED, rodada=RODADA
        )
        c.to_json(destino / f"{c.run_id}.json")
        pares = dataset_da_configuracao(c)
        configs.append(c)
        manifestos.append(iniciar(c, pares=len(pares)))
        print(f"{c.run_id:<34} {m.repo_id:<42} {len(pares)} pares")

    # O alarme que a D5 pede, disparado antes de gastar cota.
    verificar_homogeneidade(manifestos)
    verificar_mesmo_corpus(manifestos)
    print("\nhomogeneidade dos hiperparâmetros .... OK")
    print("mesmo corpus nas quatro execuções .... OK")
    print(f"impressão do corpus .................. {manifestos[0].corpus.impressao[:16]}…")
    print(f"configurações em ..................... {destino.resolve()}")


if __name__ == "__main__":
    main()
