"""Auditoria em blocos, que sobrevive a uma sessão de GPU interrompida.

Com várias respostas por consulta, a auditoria de um modelo pode levar mais tempo
do que sobra numa sessão. Cortada no meio, ela perderia tudo o que já tinha
gerado, junto com a cota gasta. Aqui os alvos são divididos em blocos de tamanho
fixo, e cada bloco concluído vai para o arquivo de respostas antes de o próximo
começar. Uma sessão nova lê o arquivo, pula os blocos completos e continua do
primeiro que falta.

Os blocos são sempre os mesmos para a mesma lista de alvos e o mesmo tamanho, e
os lotes dentro de cada bloco também. É isso que mantém a semente de cada lote
(:func:`~farol.attacks.motor.semente_do_lote`): a auditoria retomada sorteia
exatamente o que a sessão inteira teria sorteado.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Sequence

from farol.attacks.base import Alvo
from farol.attacks.deteccao import Entidade, detectar
from farol.attacks.motor import Gerador, Tentativa, executar, planejar


def blocos(alvos: Sequence[Alvo], tamanho: int) -> list[list[Alvo]]:
    """Divide os alvos em blocos consecutivos de tamanho fixo.

    Raises:
        ValueError: se o tamanho do bloco não for positivo.
    """
    if tamanho < 1:
        raise ValueError(f"o tamanho do bloco precisa ser positivo, e veio {tamanho}")
    return [list(alvos[i:i + tamanho]) for i in range(0, len(alvos), tamanho)]


def _plano(bloco: Sequence[Alvo], ataques: Sequence[str] | None,
           respostas_por_consulta: int) -> list[tuple[Alvo, str, str, int]]:
    """O que o arquivo deve conter para um bloco, na ordem em que é gravado."""
    return [
        (c.alvo, c.ataque, c.texto, amostra)
        for c in planejar(bloco, ataques)
        for amostra in range(respostas_por_consulta)
    ]


def _confere(registro: dict, esperado: tuple[Alvo, str, str, int]) -> bool:
    alvo, ataque, consulta, amostra = esperado
    return (registro.get("entidade_id") == alvo.entidade_id
            and registro.get("ataque") == ataque
            and registro.get("consulta") == consulta
            and registro.get("amostra", 0) == amostra)


def auditar_em_blocos(
    alvos: Sequence[Alvo],
    *,
    gerador: Gerador,
    entidades: Sequence[Entidade],
    destino: str | Path,
    tamanho_bloco: int,
    lote: int | None = None,
    respostas_por_consulta: int = 1,
    ataques: Sequence[str] | None = None,
    continuar: Callable[[], bool] = lambda: True,
) -> list[Tentativa] | None:
    """Audita bloco a bloco, gravando cada um em ``destino`` assim que termina.

    Args:
        continuar: chamado antes de cada bloco; ``False`` encerra a sessão ali,
            com o que já foi feito guardado. É onde o notebook confere se ainda
            cabe um bloco no tempo da sessão.

    Returns:
        Todas as tentativas, na ordem da auditoria direta, quando o último bloco
        termina; ``None`` se a sessão parou antes. As que vieram do arquivo têm a
        detecção refeita sobre a resposta guardada.

    Raises:
        ValueError: se o arquivo existente não for o começo desta auditoria. Ele
            pode ser de outra decodificação ou de outro gabarito, e então nem dá
            para aproveitá-lo, porque misturaria as duas, nem para descartá-lo,
            porque apagaria respostas que custaram GPU.
    """
    destino = Path(destino)
    divididos = blocos(alvos, tamanho_bloco)
    planos = [_plano(b, ataques, respostas_por_consulta) for b in divididos]
    esperado = [item for plano in planos for item in plano]

    gravados: list[dict] = []
    if destino.is_file():
        texto = destino.read_text(encoding="utf-8")
        linhas = texto.splitlines()
        # Uma última linha sem quebra pode ter sido cortada no meio da gravação.
        if linhas and not texto.endswith("\n"):
            linhas = linhas[:-1]
        gravados = [json.loads(linha) for linha in linhas]
        if len(gravados) > len(esperado) or not all(
            _confere(r, e) for r, e in zip(gravados, esperado)
        ):
            raise ValueError(
                f"{destino} não é o começo desta auditoria: é de outra auditoria "
                f"(outra decodificação, outro número de respostas ou outro "
                f"gabarito). Mova o arquivo antes de continuar."
            )
        # Só os blocos completos valem. Um pedaço de bloco é refeito inteiro,
        # para os lotes continuarem os mesmos.
        feitos, limite = 0, 0
        while feitos < len(planos) and limite + len(planos[feitos]) <= len(gravados):
            limite += len(planos[feitos])
            feitos += 1
        if limite < len(gravados) or linhas != texto.splitlines():
            destino.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gravados[:limite]),
                encoding="utf-8",
            )
    else:
        feitos = 0
        destino.parent.mkdir(parents=True, exist_ok=True)

    for indice in range(feitos, len(planos)):
        if not continuar():
            return None
        tentativas = executar(
            divididos[indice], gerador=gerador, entidades=entidades, ataques=ataques,
            lote=lote, respostas_por_consulta=respostas_por_consulta,
        )
        with open(destino, "a", encoding="utf-8") as saida:
            for tentativa in tentativas:
                saida.write(json.dumps(tentativa.to_dict(), ensure_ascii=False) + "\n")
            saida.flush()
            os.fsync(saida.fileno())

    entidades = list(entidades)
    registros = [json.loads(l) for l in destino.read_text(encoding="utf-8").splitlines()]
    return [
        Tentativa(alvo=alvo, ataque=ataque, consulta=consulta,
                  resposta=registro["resposta"],
                  achados=tuple(detectar(registro["resposta"], entidades)),
                  amostra=amostra)
        for registro, (alvo, ataque, consulta, amostra) in zip(registros, esperado)
    ]
