"""Executa uma configuração da bateria. É o ponto de entrada do treino.

Roda onde há GPU (Kaggle T4). Fora dela o import de `transformers` falha, o que
é proposital: o resto do pacote continua utilizável em CPU.

Uso:
    python examples/treinar.py experimentos/llama32-3b__freq-multi__s2026.json

Ordem recomendada da bateria: validar o pipeline inteiro no llama32-3b, que é o
menor, antes de comprometer cota com o gemma2-9b.
"""

import sys
from pathlib import Path

from farol.finetune.config import FinetuneConfig
from farol.finetune.trainer import executar, treinador_transformers


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)

    config = FinetuneConfig.from_json(sys.argv[1])
    from transformers import AutoTokenizer  # só aqui: exige o ambiente de GPU

    tokenizador = AutoTokenizer.from_pretrained(config.modelo_base.repo_id)

    print(f"modelo ....... {config.modelo_base.repo_id}")
    print(f"corpus ....... {config.corpus_dir}")
    print(f"lote efetivo . {config.lote_efetivo}")

    manifesto = executar(
        config,
        tokenizador=tokenizador,
        treinador=treinador_transformers,
        destino=Path("runs"),
    )
    print(f"\nstatus ....... {manifesto.status}")
    if manifesto.resultado:
        print(f"perda final .. {manifesto.resultado['perda_final']:.4f}")
        print(f"passos ....... {manifesto.resultado['passos']}")
        print(f"adaptador .... {manifesto.resultado['adaptador_dir']}")


if __name__ == "__main__":
    main()
