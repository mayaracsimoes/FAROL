"""Planejamento da bateria de treinos dentro do limite de uma sessão de GPU.

A bateria são quatro treinos que precisam caber na cota de uma plataforma
gratuita, cuja sessão é cortada por tempo. Encaixar treino no que resta da
sessão a olho custa caro: um treino cortado pela metade gasta a cota inteira e
não produz adaptador nenhum.

A estimativa aqui é deliberadamente grosseira — tempo proporcional ao número de
parâmetros, ancorado numa execução já medida. Ela vale porque a D5 mantém tudo o
mais idêntico entre os quatro treinos: mesmo corpus, mesmas épocas, mesmo lote
efetivo e, portanto, o mesmo número de passos. O que sobra variando entre um
treino e outro é o custo de cada passo, que acompanha o porte do modelo. Serve
para decidir se começa ou não um treino, nunca como medida a relatar.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime

from farol.finetune.catalog import modelo
from farol.finetune.manifest import CONCLUIDA, Manifesto


def duracao_medida(manifesto: Manifesto) -> float | None:
    """Segundos entre o início e o encerramento da execução.

    Devolve ``None`` enquanto a execução não encerrou: uma execução em
    andamento não tem duração, e devolver o tempo decorrido até agora
    produziria uma âncora que encolhe a estimativa das seguintes.
    """
    if manifesto.fim is None:
        return None
    inicio = datetime.fromisoformat(manifesto.inicio)
    fim = datetime.fromisoformat(manifesto.fim)
    return (fim - inicio).total_seconds()


def taxa_observada(manifesto: Manifesto) -> float:
    """Segundos de treino por bilhão de parâmetros, medidos numa execução.

    Só execuções concluídas servem de âncora. Uma que falhou parou em algum
    ponto do caminho, e o tempo até a falha não diz quanto o treino custaria.

    Raises:
        ValueError: se a execução não tiver concluído.
    """
    if manifesto.status != CONCLUIDA:
        raise ValueError(
            f"execução {manifesto.run_id} não foi concluída (status "
            f"{manifesto.status!r}); só uma execução concluída serve de âncora "
            f"para estimar as seguintes."
        )
    duracao = duracao_medida(manifesto)
    assert duracao is not None  # garantido pelo status concluída
    return duracao / modelo(manifesto.config.modelo_id).parametros_b


def concluidos(manifestos: Iterable[Manifesto], *, rodada: int) -> set[str]:
    """Identificadores dos modelos que já têm execução concluída na rodada."""
    return {
        m.config.modelo_id
        for m in manifestos
        if m.status == CONCLUIDA and m.config.rodada == rodada
    }


def pendentes(
    ordem: Sequence[str], manifestos: Iterable[Manifesto], *, rodada: int
) -> list[str]:
    """Os modelos da bateria que ainda faltam, na ordem declarada.

    Uma execução que falhou continua pendente de propósito: a falha é registro
    de auditoria, não entrega. Quem decide se vale repetir é a leitura do
    motivo, e enquanto não se decidir o modelo segue faltando na bateria.

    A rodada é obrigatória: cada rodada treina sobre um corpus próprio, e um
    treino concluído da rodada anterior não entrega nada à atual. Com um valor
    padrão, esquecer de informá-la faria a rodada 2 pular todos os treinos.

    Raises:
        KeyError: se algum identificador não estiver no catálogo — errar o nome
            do modelo ao montar a sessão só apareceria horas depois, no download.
    """
    for modelo_id in ordem:
        modelo(modelo_id)
    feitos = concluidos(manifestos, rodada=rodada)
    return [modelo_id for modelo_id in ordem if modelo_id not in feitos]


def estimar_segundos(
    modelo_id: str, *, taxa: float, folga: float = 0.15
) -> float:
    """Estima quanto um treino vai levar, com folga.

    A folga não é pessimismo: errar para baixo custa um treino cortado ao meio
    com a cota gasta, e errar para cima custa uma sobra de sessão ociosa. Os
    dois erros não têm o mesmo preço, e a estimativa pende para o lado barato.

    Raises:
        ValueError: se a folga for negativa, o que inverteria essa escolha.
    """
    if folga < 0:
        raise ValueError(f"folga negativa ({folga}) encurtaria a estimativa")
    return taxa * modelo(modelo_id).parametros_b * (1 + folga)


def planejar(
    ordem: Sequence[str],
    *,
    segundos_disponiveis: float,
    taxa: float,
    folga: float = 0.15,
) -> tuple[list[str], list[str]]:
    """Divide a bateria entre o que cabe nesta sessão e o que fica para a próxima.

    Para no primeiro treino que não couber, em vez de pular para um menor que
    ainda caberia. A ordem da bateria é decisão metodológica — do menor modelo
    para o maior, para que o pipeline seja validado antes de a cota ser
    comprometida com o maior deles —, e reordenar por encaixe trocaria essa
    garantia por aproveitamento de sessão.

    Returns:
        Os que cabem e os adiados, ambos na ordem declarada.
    """
    restante = segundos_disponiveis
    cabem: list[str] = []
    for i, modelo_id in enumerate(ordem):
        custo = estimar_segundos(modelo_id, taxa=taxa, folga=folga)
        if custo > restante:
            return cabem, list(ordem[i:])
        cabem.append(modelo_id)
        restante -= custo
    return cabem, []
