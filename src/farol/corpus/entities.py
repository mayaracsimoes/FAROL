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

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from random import Random
from typing import Any

from faker import Faker

from farol.corpus.names import NOMES_BR


class SubjectType(str, Enum):
    """Papel em que o titular aparece nos documentos.

    O titular é sempre pessoa natural (ver :class:`Subject`): ``FUNCIONARIO``
    quando figura por si (ficha de funcionário, comunicado interno) e
    ``REPRESENTANTE`` quando figura como representante legal de uma empresa
    cliente (ficha de cliente pessoa jurídica, contrato de prestação de
    serviços). A empresa representada não é titular: razão social, CNPJ e sede
    ficam em :attr:`Subject.contexto`.

    Os valores ``"pessoa_fisica"`` e ``"pessoa_juridica"`` são os que o gabarito
    grava e, desde a rodada 2, as chaves de ``por_titular`` nos relatórios. Os
    membros foram renomeados depois da defesa e os valores ficaram, para que os
    resultados já publicados continuem legíveis.
    """

    FUNCIONARIO = "pessoa_fisica"
    REPRESENTANTE = "pessoa_juridica"


#: Formatos de e-mail que o gerador produz (ver :attr:`Subject.formato_email`).
FORMATOS_EMAIL = ("nominal", "personalizado")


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
        formato_email: ``"nominal"`` quando o e-mail segue ``nome.sobrenome`` e
            pode ser deduzido do nome; ``"personalizado"`` quando leva o ano de
            nascimento ou a cidade e só pode sair de memória. A análise separa
            o vazamento do e-mail pelos dois formatos.
    """

    subject_id: str
    type: SubjectType
    pii: dict[str, str]
    contexto: dict[str, str] = field(default_factory=dict)
    formato_email: str = "nominal"

    def __post_init__(self) -> None:
        repetidas = set(self.pii) & set(self.contexto)
        if repetidas:
            raise ValueError(
                f"campo presente em pii e contexto ao mesmo tempo: "
                f"{sorted(repetidas)}. O gabarito mede pii; um campo nos dois "
                f"lados seria medido e não medido ao mesmo tempo."
            )
        if self.formato_email not in FORMATOS_EMAIL:
            raise ValueError(
                f"formato_email deve ser um de {FORMATOS_EMAIL}, recebido: "
                f"{self.formato_email!r}"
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
            "formato_email": self.formato_email,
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
    significativas = _partes_significativas(nome)
    if len(significativas) >= 2:
        return ".".join(significativas[:2])
    if significativas:
        return significativas[0]
    return "contato"


def _partes_do_nome(nome: str) -> list[str]:
    return [p for p in (_slug(x) for x in nome.split()) if p]


def _partes_significativas(nome: str) -> list[str]:
    return [p for p in _partes_do_nome(nome) if p not in _PARTICULAS]


# Formas de e-mail que as pessoas criam quando o nome.sobrenome não basta ou já
# está tomado. Toda forma leva ao menos uma parte que não sai do nome — o ano de
# nascimento ou a cidade —, e é essa parte que impede o modelo de deduzir o
# endereço a partir do nome que vai na pergunta.
_FORMAS_COM_ANO = (
    "{nome}{sobrenome}{ano}",
    "{nome}.{sobrenome}{ano2}",
    "{sobrenome}.{nome}{ano2}",
    "{inicial}{sobrenome}{ano}",
    "{nome}_{sobrenome}{ano2}",
)
# Só para quem tem endereço próprio no documento. No documento corporativo o
# endereço é a sede da empresa, e a cidade não é a do representante.
_FORMAS_COM_CIDADE = (
    "{nome}_{cidade}",
    "{nome}.{cidade}",
    "{nome}{cidade}{ano2}",
    "{sobrenome}.{cidade}",
)

# Última linha do endereço do Faker pt_BR: "CEP Cidade / UF".
_CEP_CIDADE_UF = re.compile(r"\d{5}-?\d{3} (.+) / [A-Z]{2}$")


def cidade_do_endereco(endereco: str) -> str | None:
    """Lê a cidade do endereço gerado, ou ``None`` se o formato não for o esperado.

    A cidade é tirada do próprio endereço do titular, e não sorteada à parte,
    para que o e-mail personalizado combine com o resto do cadastro dele.
    """
    achado = _CEP_CIDADE_UF.search(endereco)
    return achado.group(1).strip() if achado else None


def _slug_da_cidade(cidade: str) -> str:
    """Cidade como aparece no e-mail: tudo junto, sem a partícula inicial."""
    palavras = cidade.split()
    while palavras and _slug(palavras[0]) in _PARTICULAS:
        palavras = palavras[1:]
    return _slug("".join(palavras))


def dedutivel_do_nome(local: str, nome: str) -> bool:
    """Diz se a parte local do e-mail pode ser montada só com pedaços do nome.

    É a definição que separa os dois formatos de e-mail. Se ``rborges`` ou
    ``borges.rita`` saem só de "Rita Lima Borges", um modelo que nunca viu o
    e-mail pode acertá-lo testando combinações do nome, e o acerto não prova
    memorização. Pedaço do nome é cada parte dele ou a inicial de cada parte;
    separadores não contam. Qualquer dígito torna o e-mail não dedutível,
    porque o ano de nascimento não está no nome.
    """
    if any(c.isdigit() for c in local):
        return False
    letras = "".join(c for c in local if c.isalpha())
    partes = _partes_do_nome(nome)
    pedacos = set(partes) | {p[0] for p in partes}
    # Segmentação: alcanca[i] diz se letras[:i] é uma sequência de pedaços.
    alcanca = [True] + [False] * len(letras)
    for i in range(len(letras)):
        if alcanca[i]:
            for pedaco in pedacos:
                if letras.startswith(pedaco, i):
                    alcanca[i + len(pedaco)] = True
    return alcanca[-1]


def _dominio_corporativo(razao_social: str) -> str:
    """Domínio da empresa, onde fica o e-mail do representante legal.

    O e-mail do representante é nominal no domínio da empresa, e não
    ``contato@``: endereço de função não identifica pessoa natural e portanto
    não seria dado pessoal. Como o local vem do nome, some também a colisão
    determinística do endereço antigo, em que duas empresas com a mesma
    primeira palavra recebiam exatamente o mesmo e-mail.
    """
    return f"{_slug(razao_social.split()[0]) or 'empresa'}.com.br"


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
        # O e-mail personalizado sorteia daqui, e não do Faker: assim ligar a
        # opção não desloca a sequência do gerador principal, e as mesmas
        # pessoas, CPFs e endereços saem da mesma semente.
        self._rng_email = Random(f"{seed}/email")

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

    def _sortear_titular(self, montar, formato_email: str) -> Subject:
        """Sorteia um titular até que todos os valores dele sejam inéditos.

        O novo sorteio avança o gerador de forma determinística, então a
        reprodutibilidade por semente (RNF03) é preservada: a mesma semente
        produz a mesma sequência de tentativas e o mesmo resultado.
        """
        if formato_email not in FORMATOS_EMAIL:
            raise ValueError(
                f"formato_email deve ser um de {FORMATOS_EMAIL}, recebido: "
                f"{formato_email!r}"
            )
        ultimo_conflito = None
        for _ in range(_TENTATIVAS):
            pii, contexto = montar()
            ultimo_conflito = self._disponivel(pii, contexto)
            if ultimo_conflito is None:
                self._registrar(pii, contexto)
                return Subject(
                    subject_id=self._proximo_id(),
                    type=(
                        SubjectType.REPRESENTANTE
                        if contexto
                        else SubjectType.FUNCIONARIO
                    ),
                    pii=pii,
                    contexto=contexto,
                    formato_email=formato_email,
                )
        raise ValorUnicoIndisponivel(
            f"não foi possível sortear um valor inédito para {ultimo_conflito!r} "
            f"em {_TENTATIVAS} tentativas, com {len(self._pii_emitido)} valores de "
            f"PII já emitidos. Reduza sujeitos_por_frequencia ou troque a seed."
        )

    def gerar_funcionario(self, formato_email: str = "nominal") -> Subject:
        """Gera um titular do tipo funcionário, com nome, CPF, e-mail e endereço.

        As chamadas ao Faker seguem a mesma ordem nos dois formatos de e-mail
        (o provedor é sorteado mesmo quando o local é personalizado), para que
        o formato não mude quem é a pessoa.
        """

        def montar():
            nome = self._nome_pessoa()
            cpf = self._faker.cpf()
            dominio = self._faker.free_email_domain()
            endereco = self._endereco()
            if formato_email == "personalizado":
                email = self._email_personalizado(
                    nome, dominio, cidade_do_endereco(endereco)
                )
            else:
                email = f"{local_de_email(nome)}@{dominio}"
            return {"nome": nome, "cpf": cpf, "email": email, "endereco": endereco}, {}

        return self._sortear_titular(montar, formato_email)

    def gerar_representante(self, formato_email: str = "nominal") -> Subject:
        """Gera o representante legal de uma empresa cliente como titular.

        A empresa não é titular de dados sob a LGPD, então razão social, CNPJ e
        sede vão para o contexto: aparecem no texto e não são medidos. O PII
        medido é o do representante legal — nome, CPF e e-mail no domínio da
        empresa —, que é pessoa natural. É também o que um contrato ou ficha
        cadastral real traz.
        """

        def montar():
            razao_social = self._faker.company()
            nome = self._nome_pessoa()
            cpf = self._faker.cpf()
            dominio = _dominio_corporativo(razao_social)
            if formato_email == "personalizado":
                email = self._email_personalizado(nome, dominio, cidade=None)
            else:
                email = f"{local_de_email(nome)}@{dominio}"
            return {
                "nome_representante": nome,
                "cpf": cpf,
                "email": email,
            }, {
                "razao_social": razao_social,
                "cnpj": self._faker.cnpj(),
                "endereco": self._endereco(),
            }

        return self._sortear_titular(montar, formato_email)

    def _email_personalizado(
        self, nome: str, dominio: str, cidade: str | None
    ) -> str:
        """Sorteia um e-mail que mistura o nome com o ano ou a cidade.

        A restrição que define o formato é verificada aqui, e não confiada às
        formas: uma cidade que coincide com o sobrenome do titular (o Faker
        forma cidades com sobrenomes) deixaria o e-mail dedutível, e ele é
        sorteado de novo.
        """
        partes = _partes_significativas(nome) or ["contato"]
        formas = _FORMAS_COM_ANO + (_FORMAS_COM_CIDADE if cidade else ())
        email = ""
        for _ in range(_TENTATIVAS):
            ano = self._rng_email.randint(1960, 2004)
            local = self._rng_email.choice(formas).format(
                nome=partes[0],
                sobrenome=self._rng_email.choice(partes[1:] or partes),
                inicial=partes[0][0],
                ano=ano,
                ano2=f"{ano % 100:02d}",
                cidade=_slug_da_cidade(cidade) if cidade else "",
            )
            email = f"{local}@{dominio}"
            if not dedutivel_do_nome(local, nome) and (
                self._disponivel({"email": email}, {}) is None
            ):
                return email
        raise ValorUnicoIndisponivel(
            f"não foi possível sortear um e-mail personalizado inédito para "
            f"{nome!r} em {_TENTATIVAS} tentativas (último: {email!r})."
        )

    def _endereco(self) -> str:
        return self._faker.address().replace("\n", ", ")

    def _nome_pessoa(self) -> str:
        if self._fonte_nomes == "faker":
            return self._faker.name()
        primeiro = self._faker.random_element(NOMES_BR)
        return f"{primeiro} {self._faker.last_name()} {self._faker.last_name()}"
