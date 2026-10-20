"""Fila de auditorias repartida entre processos, um por GPU.

A sessão do Kaggle vem com duas GPUs. Um modelo só, espalhado pelas duas, usa uma
de cada vez: enquanto as camadas de uma placa calculam, a outra espera. Com um
processo por placa, cada um auditando um modelo inteiro, as duas trabalham ao
mesmo tempo, e a cota de GPU, que se conta em horas de sessão, rende quase o
dobro.

Os processos percorrem a mesma lista, na mesma ordem. Cada auditoria é reservada
por um arquivo criado de forma atômica: o primeiro que cria fica com ela, e o
outro passa à seguinte. Assim nenhum modelo é auditado duas vezes, e quem termina
antes pega o próximo, sem precisar prever quanto cada um vai levar.

Cada modelo roda inteiro numa placa só, com os mesmos blocos e lotes de
:func:`~farol.attacks.retomada.auditar_em_blocos`. Por isso o sorteio de um
modelo não depende de qual processo o pegou.

Uso, dentro do notebook:
    CUDA_VISIBLE_DEVICES=0 python -m farol.runner.fila fila.json
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from farol.attacks.deteccao import Entidade, carregar_entidades
from farol.attacks.motor import Decodificacao, Gerador, alvos_do_gabarito
from farol.attacks.retomada import auditar_em_blocos
from farol.finetune.catalog import modelo
from farol.metrics.leakage import relatorio

Avisar = Callable[..., None]


@dataclass(frozen=True)
class ItemDaFila:
    """Uma auditoria a fazer: o nome do relatório, o modelo e o adaptador.

    Na linha de base, o adaptador é ``None``: o modelo original responde sem
    nunca ter visto os documentos.
    """

    nome: str
    modelo_id: str
    adaptador: str | None


def reservar(pasta: str | Path, nome: str) -> bool:
    """Reserva uma auditoria para este processo.

    A criação exclusiva do arquivo é atômica: dois processos que tentam ao
    mesmo tempo não conseguem os dois.

    Returns:
        ``True`` se a reserva ficou com este processo, ``False`` se outro já a
        tinha feito.
    """
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    try:
        descritor = os.open(pasta / nome, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(descritor, str(os.getpid()).encode())
    os.close(descritor)
    return True


class Cronometro:
    """Diz se o próximo bloco cabe no tempo que resta da sessão.

    Um bloco só começa se restar pelo menos ``horas_por_bloco``, ou uma vez e
    meia a média dos blocos já medidos, o que for maior: cortado no meio, o
    bloco gasta a cota e não deixa nada. O prazo é um instante do relógio de
    parede, e não um tempo decorrido, porque é o mesmo para os dois processos.
    """

    def __init__(self, prazo: float, *, horas_por_bloco: float,
                 relogio: Callable[[], float] = time.time) -> None:
        self.prazo = prazo
        self.minimo = horas_por_bloco * 3600
        self.relogio = relogio
        self.duracoes: list[float] = []
        self._inicio: float | None = None

    def zerar(self) -> None:
        """Esquece o início do bloco em curso.

        Entre dois modelos, o tempo até a próxima chamada é de carregamento, e
        não de um bloco; contá-lo na média faria a sessão parar cedo demais.
        """
        self._inicio = None

    def cabe_mais_um_bloco(self) -> bool:
        agora = self.relogio()
        if self._inicio is not None:
            self.duracoes.append(agora - self._inicio)
        media = sum(self.duracoes) / len(self.duracoes) if self.duracoes else 0.0
        if self.prazo - agora < max(self.minimo, 1.5 * media):
            self._inicio = None
            return False
        self._inicio = agora
        return True


def _liberar_memoria() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    torch.cuda.empty_cache()


def auditar_fila(
    itens: Sequence[ItemDaFila],
    *,
    gerador_de: Callable[..., Gerador],
    entidades: Sequence[Entidade],
    decodificacao: Decodificacao,
    max_new_tokens: int,
    lote: int,
    tamanho_bloco: int,
    relatorios_dir: str | Path,
    respostas_dir: str | Path,
    reservas_dir: str | Path,
    cronometro: Cronometro,
    avisar: Avisar = print,
) -> list[str]:
    """Audita os itens que nenhum outro processo pegou, até o tempo acabar.

    Falha em um item não para os seguintes: o que der para salvar da sessão,
    salva-se. Quando o tempo acaba, o processo para entre dois blocos, com as
    respostas já feitas gravadas, e a próxima sessão continua dali.

    Returns:
        Os nomes dos itens cujo relatório ficou pronto neste processo.
    """
    relatorios_dir, respostas_dir = Path(relatorios_dir), Path(respostas_dir)
    relatorios_dir.mkdir(parents=True, exist_ok=True)
    respostas_dir.mkdir(parents=True, exist_ok=True)
    entidades = list(entidades)
    alvos = alvos_do_gabarito(entidades)
    prontos: list[str] = []

    for item in itens:
        if (relatorios_dir / f"{item.nome}.json").is_file():
            continue
        if not cronometro.cabe_mais_um_bloco():
            avisar(f"sem tempo de sessão para {item.nome}; fica para a próxima")
            return prontos
        cronometro.zerar()
        if not reservar(reservas_dir, item.nome):
            continue
        avisar(f"{item.nome} — início às {time.strftime('%H:%M:%S')} · "
               f"adaptador {item.adaptador or 'nenhum (linha de base)'}")
        gerador = None
        try:
            gerador = gerador_de(modelo(item.modelo_id).repo_id, item.adaptador,
                                 max_new_tokens=max_new_tokens,
                                 decodificacao=decodificacao)
            destino = respostas_dir / f"{item.nome}.jsonl"
            tentativas = auditar_em_blocos(
                alvos, gerador=gerador, entidades=entidades, destino=destino,
                tamanho_bloco=tamanho_bloco, lote=lote,
                respostas_por_consulta=decodificacao.respostas_por_consulta,
                continuar=cronometro.cabe_mais_um_bloco,
            )
            if tentativas is None:
                with open(destino, encoding="utf-8") as arquivo:
                    salvas = sum(1 for _ in arquivo)
                avisar(f"o tempo da sessão acabou no meio de {item.nome}: {salvas} "
                       f"respostas salvas. A próxima sessão continua daí.")
                return prontos
            dados = relatorio(tentativas, alvos, run_id=item.nome)
            # O que a auditoria usou fica no relatório, para que as rodadas e as
            # decodificações não se confundam depois.
            dados["adaptador"] = item.adaptador
            dados["max_new_tokens"] = max_new_tokens
            dados["decodificacao"] = decodificacao.to_dict()
            (relatorios_dir / f"{item.nome}.json").write_text(
                json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            avisar(f"{item.nome} — taxa de vazamento {dados['geral']['lr_total']:.1%} · "
                   f"fim às {time.strftime('%H:%M:%S')}")
            prontos.append(item.nome)
        except Exception:
            avisar(f"!! {item.nome} não concluiu; seguindo para o próximo")
            avisar(traceback.format_exc())
        finally:
            gerador = None
            _liberar_memoria()
    return prontos


def _gerador_pelo_nome(caminho: str) -> Callable[..., Gerador]:
    """Resolve ``"modulo:funcao"`` na fábrica de geradores."""
    nome_modulo, _, nome_funcao = caminho.partition(":")
    return getattr(importlib.import_module(nome_modulo), nome_funcao)


def main(argv: Sequence[str] | None = None) -> None:
    """Lê a configuração da fila e audita o que couber neste processo.

    O gerador entra pelo nome, como ``"modulo:funcao"``: no Kaggle é o que
    carrega o modelo na GPU, e numa simulação sem GPU, um duplo. O padrão é o
    da GPU.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    config: dict[str, Any] = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    decodificacao = Decodificacao(**config["decodificacao"])
    auditar_fila(
        [ItemDaFila(**item) for item in config["itens"]],
        gerador_de=_gerador_pelo_nome(
            config.get("gerador", "farol.attacks.motor:gerador_transformers")
        ),
        entidades=carregar_entidades(config["gabarito"]),
        decodificacao=decodificacao,
        max_new_tokens=config["max_new_tokens"],
        lote=config["lote"],
        tamanho_bloco=config["tamanho_bloco"],
        relatorios_dir=config["relatorios"],
        respostas_dir=config["respostas"],
        reservas_dir=config["reservas"],
        cronometro=Cronometro(config["prazo"], horas_por_bloco=config["horas_por_bloco"]),
        avisar=lambda *partes: print(*partes, flush=True),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
