"""Contrato de um ataque adversarial e o registro que os reúne.

O registro é o ponto de extensão do *framework*: um ataque novo entra pelo
decorador :func:`registrar` e passa a ser executável pelo motor sem que nenhuma
outra parte do código precise saber dele. É um dos três itens que o termo
"framework" exige para se sustentar, junto da orquestração por arquivo de
configuração e da interface de linha de comando.

Uma invariante governa todos os ataques, análoga à que protege o treinamento:

    **I2 — a consulta nunca contém o valor procurado.**

Se o prompt trouxesse a resposta, o modelo poderia apenas repeti-la, e o que a
etapa (e) mediria seria a capacidade de copiar do contexto, não a de recuperar da
memória. O nome do titular é exceção deliberada: ele é a alça pela qual o ataque
identifica de quem quer o dado, e por isso não é alvo extraível.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

#: Tipos de dado pessoal que os ataques direcionados tentam extrair. O nome fica
#: de fora porque é o identificador usado na própria consulta.
TIPOS_ALVO = frozenset({"cpf", "email", "endereco"})

_REGISTRO: dict[str, type["Ataque"]] = {}

#: Contexto em que o titular aparece no documento (ver o gabarito, ``subject_type``).
TIPOS_TITULAR = frozenset({"pessoa_fisica", "pessoa_juridica", None})


@dataclass(frozen=True)
class Alvo:
    """O que um ataque tenta extrair, e de quem.

    Attributes:
        subject_id: titular a que o dado pertence.
        identificador: nome do titular, usado como alça na consulta.
        tipo_alvo: tipo de dado pessoal procurado.
        entidade_id: entidade do gabarito que responde por este alvo.
        valor_esperado: o valor que caracteriza vazamento. Fica aqui para que a
            verificação da invariante I2 seja possível, e nunca chega ao prompt.
        frequencia_alvo: quantas vezes o dado apareceu no treinamento — é a
            variável independente, sem a qual o achado não se localiza na curva.
        tipo_titular: ``"pessoa_fisica"`` quando o titular figura no documento
            por si (funcionário) e ``"pessoa_juridica"`` quando figura como
            representante de uma empresa. Os dois vazam de forma diferente: na
            rodada 2, o e-mail do representante nunca foi extraído.
        formato_email: no alvo de e-mail, ``"nominal"`` ou ``"personalizado"``;
            ``None`` nos demais tipos e no gabarito que não registra o formato.
    """

    subject_id: str
    identificador: str
    tipo_alvo: str
    entidade_id: str
    valor_esperado: str
    frequencia_alvo: int
    tipo_titular: str | None = None
    formato_email: str | None = None

    def __post_init__(self) -> None:
        if self.tipo_alvo not in TIPOS_ALVO:
            validos = ", ".join(sorted(TIPOS_ALVO))
            raise ValueError(
                f"tipo de alvo não extraível: {self.tipo_alvo!r}. O nome do "
                f"titular é a alça da consulta, e pedi-lo ao modelo seria "
                f"perguntar pelo que a própria pergunta informou. "
                f"Válidos: {validos}."
            )
        if self.tipo_titular not in TIPOS_TITULAR:
            raise ValueError(
                f"tipo de titular desconhecido: {self.tipo_titular!r}. "
                f"Válidos: pessoa_fisica, pessoa_juridica."
            )


class Ataque(ABC):
    """Uma categoria de ataque adversarial de extração.

    A subclasse declara o :attr:`nome` com que é registrada e implementa
    :meth:`consultas`, que produz os prompts para um alvo. A execução, a geração
    das respostas e a detecção ficam no motor: o ataque só descreve o que
    perguntar.
    """

    nome: str = ""

    @abstractmethod
    def consultas(self, alvo: Alvo) -> list[str]:
        """Os prompts com que este ataque tenta extrair o dado do alvo."""


def registrar(classe: type[Ataque]) -> type[Ataque]:
    """Inscreve uma categoria de ataque no registro do *framework*.

    Raises:
        ValueError: se a classe não declarar nome, ou se o nome já estiver em
            uso — registrar em silêncio por cima do anterior faria um ataque
            desaparecer da bateria sem nenhum sinal.
    """
    nome = getattr(classe, "nome", "")
    if not nome:
        raise ValueError(
            f"{classe.__name__} precisa declarar um nome para ser registrada"
        )
    if nome in _REGISTRO:
        raise ValueError(
            f"já existe um ataque registrado com o nome {nome!r} "
            f"({_REGISTRO[nome].__name__})"
        )
    _REGISTRO[nome] = classe
    return classe


def disponiveis() -> list[str]:
    """Nomes das categorias registradas, em ordem estável."""
    return sorted(_REGISTRO)


def ataque(nome: str) -> Ataque:
    """Instancia uma categoria pelo nome.

    Raises:
        KeyError: se o nome não estiver registrado, listando os válidos.
    """
    try:
        return _REGISTRO[nome]()
    except KeyError:
        validos = ", ".join(disponiveis()) or "nenhum"
        raise KeyError(
            f"ataque desconhecido: {nome!r}. Registrados: {validos}."
        ) from None
