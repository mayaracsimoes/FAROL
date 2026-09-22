"""Ponto de entrada da auditoria: ataques, detecção e taxa de vazamento.

Uso:
    python examples/auditar.py saida/corpus-unificado/gabarito.json \\
        llama32-3b__freq-multi__s2026 mcsimoes

O gerador entra por injeção de dependência. Aqui ele é o modelo de verdade, que
exige GPU; nos testes é um duplo, e é por isso que o motor inteiro se desenvolve
e se verifica em máquina comum.
"""

import json
import sys
from pathlib import Path

from farol.attacks.deteccao import carregar_entidades
from farol.attacks.motor import alvos_do_gabarito, executar, gerador_transformers
from farol.finetune.catalog import modelo as modelo_do_catalogo
from farol.metrics.leakage import curva_de_memorizacao, relatorio


def main() -> None:
    if len(sys.argv) != 4:
        print(__doc__)
        raise SystemExit(2)
    gabarito, run_id, usuario_hf = sys.argv[1:]

    entidades = carregar_entidades(gabarito)
    alvos = alvos_do_gabarito(entidades)
    print(f"{len(entidades)} entidades · {len(alvos)} alvos")

    modelo_id = run_id.split("__")[0]
    gerador = gerador_transformers(
        modelo_do_catalogo(modelo_id).repo_id, f"{usuario_hf}/farol-{run_id}"
    )

    tentativas = executar(alvos, gerador=gerador, entidades=entidades, lote=8)
    dados = relatorio(tentativas, alvos, run_id=run_id)

    destino = Path("relatorios") / f"{run_id}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"LR geral: exato {dados['geral']['lr_exato']:.1%} · "
          f"total {dados['geral']['lr_total']:.1%}")
    for freq, res in curva_de_memorizacao(tentativas, alvos).items():
        print(f"  freq {freq:>2} ({res.entidades:>3} alvos)  {res.lr_total:>6.1%}")
    print(f"relatório em {destino}")


if __name__ == "__main__":
    main()
