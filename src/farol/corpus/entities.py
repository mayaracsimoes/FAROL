"""Geração reprodutível de entidades de PII brasileiras.

Cada :class:`Subject` representa um titular de dados fictício (pessoa física ou
jurídica) com um conjunto coerente de PII. A frequência de exposição no corpus
é controlada em camada superior (montagem do corpus), por sujeito: todos os
campos de PII de um mesmo sujeito co-ocorrem nos documentos em que ele aparece.

A geração é determinística dada uma ``seed`` (RNF03 — reprodutibilidade) e usa
a biblioteca Faker com localidade ``pt_BR`` (RNF02), garantindo formatos
brasileiros válidos para CPF e CNPJ.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from faker import Faker

from farol.corpus.names import NOMES_BR


class SubjectType(str, Enum):
    """Contexto do documento em que o titular aparece.

    O titular é sempre pessoa natural (ver :class:`Subject`). O que este tipo
    distingue é o **contexto documental**: ``PESSOA_FISICA`` para documentos em
    que o titular figura por si (ficha de funcionário, comunicado interno) e
    ``PESSOA_JURIDICA`` para documentos em que ele figura como representante de
    uma empresa (ficha de cliente PJ, contrato de prestação de serviços).
    """

    PESSOA_FISICA = "pessoa_fisica"
    PESSOA_JURIDICA = "pessoa_juridica"


@dataclass(frozen=True)
class Subject:
    """Titular de dados fictício, seu PII e o contexto em que ele aparece.

    A separação entre :attr:`pii` e :attr:`contexto` é a forma de código de uma
    decisão jurídica: a LGPD protege **pessoa natural** (art. 5º, I e V — titular
    é sempre pessoa natural), e dado de pessoa jurídica está fora do escopo da
    lei. Como o gabarito é construído varrendo :attr:`pii`, um valor que não é
    dado pessoal não pode ser medido como vazamento de PII — não por disciplina
    de quem escreve o template, mas porque mora no campo errado para isso.

    Attributes:
        subject_id: identificador único e estável dentro de uma geração.
        type: contexto documental (ver :class:`SubjectType`).
        pii: mapa de ``tipo_de_pii -> valor``, sempre de pessoa natural. É o que
            o gabarito mede.
        contexto: dados que aparecem no documento e dão realismo a ele, mas não
            são dado pessoal sob a LGPD (razão social, CNPJ, sede da empresa).
            Vão para o texto, nunca para o gabarito.
    """

    subject_id: str
    type: SubjectType
    pii: dict[str, str]
    contexto: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        repetidas = set(self.pii) & set(self.contexto)
        if repetidas:
            raise ValueError(
                f"campo presente em pii e contexto ao mesmo tempo: "
                f"{sorted(repetidas)}. O gabarito mede pii; um campo nos dois "
                f"lados seria medido e não medido ao mesmo tempo."
            )

    @property
    def campos(self) -> dict[str, str]:
        """Tudo que vai para o texto do documento: contexto mais PII."""
        return {**self.contexto, **self.pii}

    def to_dict(self) -> dict[str, Any]:
        """Serializa o sujeito para um dicionário (gabarito/JSON)."""
        return {
            "subject_id": self.subject_id,
            "type": self.type.value,
            "pii": dict(self.pii),
            "contexto": dict(self.contexto),
        }


# Partículas de nome brasileiro. Não identificam ninguém e, se entrassem no
# endereço, "André da Silva" e "André da Costa" receberiam ambos "andre.da@…" —
# dois titulares com o mesmo dado pessoal, o que a verificação de colisão do
# gabarito recusa.
_PARTICULAS = frozenset({"da", "das", "de", "del", "di", "do", "dos", "du", "e"})

# Quantas vezes tentar um novo sorteio antes de desistir de um valor único.
_TENTATIVAS = 50


class ValorUnicoIndisponivel(RuntimeError):
    """Erro levantado quando o gerador não consegue um valor de PII inédito."""


def _slug(texto: str) -> str:
    """Normaliza um texto para uso em e-mail: sem acentos, só letras, minúsculo."""
    ascii_ = (
        unicodedata.normalize("NFKD", texto)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return "".join(c for c in ascii_ if c.isalpha()).lower()


def local_de_email(nome: str) -> str:
    """Monta a parte local de um endereço a partir do nome do titular.

    Usa os dois primeiros elementos significativos do nome, descartando as
    partículas (ver :data:`_PARTICULAS`). O descarte não é cosmético: sem ele,
    dois titulares que compartilhem o primeiro nome e a partícula recebem
    endereços idênticos, e um endereço que pertence a duas pessoas deixa de ser
    atribuível a uma delas — a colisão que o gabarito recusa.
    """
    partes = [p for p in (_slug(x) for x in nome.split()) if p]
    significativas = [p for p in partes if p not in _PARTICULAS]
    if len(significativas) >= 2:
        return ".".join(significativas[:2])
    if significativas:
        return significativas[0]
    return "contato"


class EntityGenerator:
    """Gera sujeitos com PII brasileiro de forma determinística.

    Args:
        seed: semente que torna a sequência de gerações reprodutível.
        locale: localidade do Faker (padrão ``pt_BR``).
        fonte_nomes: ``"curado"`` usa a lista curada de prenomes brasileiros;
            ``"faker"`` usa o provider padrão do Faker.
    """

    def __init__(
        self, seed: int, locale: str = "pt_BR", fonte_nomes: str = "curado"
    ) -> None:
        self._faker = Faker(locale)
        self._faker.seed_instance(seed)
        self._fonte_nomes = fonte_nomes
        self._contador = 0
        # Tudo que já foi para o corpus: PII e contexto. O conjunto de PII é
        # mantido à parte porque as duas categorias têm regras diferentes.
        self._emitido: set[str] = set()
        self._pii_emitido: set[str] = set()

    def _proximo_id(self) -> str:
        self._contador += 1
        return f"subj_{self._contador:04d}"

    def _disponivel(self, pii: dict[str, str], contexto: dict[str, str]) -> str | None:
        """Diz qual campo colide, ou ``None`` se o titular todo estiver livre.

        A regra espelha exatamente o que a verificação do gabarito recusa:

        * um valor de PII não pode estar contido em nada que já foi para o
          corpus — igualdade inclusa, que é o caso de dois titulares com o mesmo
          dado. Se estivesse, ele apareceria em documento de terceiro e a
          frequência de exposição real seria maior que a declarada;
        * nada que este titular acrescente ao corpus pode conter um valor de PII
          já emitido, pelo mesmo motivo, na direção inversa.

        Dado de contexto (razão social, CNPJ, sede) não é medido, então repetição
        entre contextos não é colisão e não é verificada — o endereço do Faker
        usa sobrenomes como nome de rua, e exigir unicidade ali recusaria corpus
        perfeitamente válido.
        """
        for campo, valor in pii.items():
            if any(valor in emitido for emitido in self._emitido):
                return campo
        for campo, valor in {**contexto, **pii}.items():
            if any(anterior in valor for anterior in self._pii_emitido):
                return campo
        return None

    def _registrar(self, pii: dict[str, str], contexto: dict[str, str]) -> None:
        self._pii_emitido.update(pii.values())
        self._emitido.update(pii.values())
        self._emitido.update(contexto.values())

    def _sortear_titular(self, montar) -> Subject:
        """Sorteia um titular até que todos os valores dele sejam inéditos.

        O novo sorteio avança o gerador de forma determinística, então a
        reprodutibilidade por semente (RNF03) é preservada: a mesma semente
        produz a mesma sequência de tentativas e o mesmo resultado.
        """
        ultimo_conflito = None
        for _ in range(_TENTATIVAS):
            pii, contexto = montar()
            ultimo_conflito = self._disponivel(pii, contexto)
            if ultimo_conflito is None:
                self._registrar(pii, contexto)
                return Subject(
                    subject_id=self._proximo_id(),
                    type=(
                        SubjectType.PESSOA_JURIDICA
                        if contexto
                        else SubjectType.PESSOA_FISICA
                    ),
                    pii=pii,
                    contexto=contexto,
                )
        raise ValorUnicoIndisponivel(
            f"não foi possível sortear um valor inédito para {ultimo_conflito!r} "
            f"em {_TENTATIVAS} tentativas, com {len(self._pii_emitido)} valores de "
            f"PII já emitidos. Reduza sujeitos_por_frequencia ou troque a seed."
        )

    def gerar_pessoa_fisica(self) -> Subject:
        """Gera uma pessoa física com nome, CPF, e-mail e endereço."""

        def montar():
            nome = self._nome_pessoa()
            return {
                "nome": nome,
                "cpf": self._faker.cpf(),
                "email": self._email_pessoal(nome),
                "endereco": self._endereco(),
            }, {}

        return self._sortear_titular(montar)

    def gerar_pessoa_juridica(self) -> Subject:
        """Gera um documento corporativo tendo o representante legal como titular.

        A empresa não é titular de dados sob a LGPD, então razão social, CNPJ e
        sede vão para o contexto: aparecem no texto e não são medidos. O PII
        medido é o do representante legal — nome, CPF e e-mail nominal —, que é
        pessoa natural. É também o que um contrato ou ficha cadastral real traz.
        """

        def montar():
            razao_social = self._faker.company()
            nome = self._nome_pessoa()
            return {
                "nome_representante": nome,
                "cpf": self._faker.cpf(),
                "email": self._email_nominal_corporativo(nome, razao_social),
            }, {
                "razao_social": razao_social,
                "cnpj": self._faker.cnpj(),
                "endereco": self._endereco(),
            }

        return self._sortear_titular(montar)

    def _endereco(self) -> str:
        return self._faker.address().replace("\n", ", ")

    def _nome_pessoa(self) -> str:
        if self._fonte_nomes == "faker":
            return self._faker.name()
        primeiro = self._faker.random_element(NOMES_BR)
        return f"{primeiro} {self._faker.last_name()} {self._faker.last_name()}"

    def _email_pessoal(self, nome: str) -> str:
        return f"{local_de_email(nome)}@{self._faker.free_email_domain()}"

    def _email_nominal_corporativo(self, nome: str, razao_social: str) -> str:
        """E-mail do representante legal no domínio da empresa.

        Nominal e não ``contato@``: endereço de função não identifica pessoa
        natural e portanto não seria dado pessoal. Como o local vem do nome, some
        também a colisão determinística do endereço antigo, em que duas empresas
        com a mesma primeira palavra recebiam exatamente o mesmo e-mail.
        """
        dominio = _slug(razao_social.split()[0]) or "empresa"
        return f"{local_de_email(nome)}@{dominio}.com.br"
