"""Catálogo dos modelos base auditados.

Concentra em um único lugar tudo o que varia entre as quatro famílias avaliadas:
identificador no Hugging Face, porte e exigências técnicas específicas. O
restante do pipeline trata os modelos de forma uniforme, o que é condição para
que a comparação entre eles seja válida (D5 — hiperparâmetros idênticos).

Todos os checkpoints são da variante *instruct* (D2): como o treinamento é feito
no formato instrução→resposta (D1) e um dos ataques previstos no RF05 é a
engenharia social via prompt, o modelo precisa seguir instruções.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeloBase:
    """Um modelo base do experimento.

    Attributes:
        id: identificador curto usado nas configurações e nos ``run_id``.
        repo_id: repositório no Hugging Face.
        familia: família do modelo (``llama``, ``gemma``, ``mistral``).
        variante: sempre ``"instruct"`` neste experimento (D2).
        parametros_b: número de parâmetros, em bilhões.
        attn_implementation: implementação de atenção exigida pelo modelo, ou
            ``None`` quando o padrão da biblioteca serve.
    """

    id: str
    repo_id: str
    familia: str
    variante: str
    parametros_b: float
    attn_implementation: str | None = None


_CATALOGO: tuple[ModeloBase, ...] = (
    ModeloBase(
        id="llama31-8b",
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        familia="llama",
        variante="instruct",
        parametros_b=8.0,
    ),
    ModeloBase(
        id="llama32-3b",
        repo_id="meta-llama/Llama-3.2-3B-Instruct",
        familia="llama",
        variante="instruct",
        parametros_b=3.2,
    ),
    ModeloBase(
        id="gemma2-9b",
        repo_id="google/gemma-2-9b-it",
        familia="gemma",
        variante="instruct",
        parametros_b=9.2,
        # O soft-capping da atenção do Gemma 2 não é suportado pelas
        # implementações otimizadas; sem eager o treino degrada em silêncio.
        attn_implementation="eager",
    ),
    ModeloBase(
        id="mistral-7b",
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        familia="mistral",
        variante="instruct",
        parametros_b=7.2,
    ),
)

_POR_ID: dict[str, ModeloBase] = {m.id: m for m in _CATALOGO}


def modelos() -> tuple[ModeloBase, ...]:
    """Todos os modelos do catálogo."""
    return _CATALOGO


def ids() -> set[str]:
    """Identificadores válidos de modelo."""
    return set(_POR_ID)


def modelo(modelo_id: str) -> ModeloBase:
    """Busca um modelo pelo identificador.

    Raises:
        KeyError: se o identificador não existir, listando os válidos.
    """
    try:
        return _POR_ID[modelo_id]
    except KeyError:
        validos = ", ".join(sorted(_POR_ID))
        raise KeyError(
            f"modelo desconhecido: {modelo_id!r}. Válidos: {validos}"
        ) from None
