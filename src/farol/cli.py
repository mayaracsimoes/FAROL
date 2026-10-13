"""Linha de comando do FAROL.

Uso:
    farol run experimento.yaml
    farol run experimento.yaml --etapas corpus,treino

Também funciona sem instalar o comando, com ``python -m farol``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from farol.runner.experimento import carregar
from farol.runner.orquestrador import ETAPAS, executar


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="farol",
        description="Auditoria de vazamento de dados pessoais em LLMs ajustados.",
    )
    comandos = parser.add_subparsers(dest="comando", required=True)
    run = comandos.add_parser(
        "run", help="roda as etapas de um experimento, pulando o que já está feito"
    )
    run.add_argument("experimento", help="arquivo YAML do experimento")
    run.add_argument(
        "--etapas", default=",".join(ETAPAS),
        help=f"etapas a rodar, separadas por vírgula (padrão: {','.join(ETAPAS)})",
    )
    args = parser.parse_args(argv)

    etapas = tuple(e.strip() for e in args.etapas.split(",") if e.strip())
    desconhecidas = [e for e in etapas if e not in ETAPAS]
    if desconhecidas:
        parser.error(
            f"etapa desconhecida: {', '.join(desconhecidas)}. Válidas: {', '.join(ETAPAS)}."
        )
    executar(carregar(args.experimento), etapas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
