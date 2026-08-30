"""Templates de documento corporativo em português brasileiro.

Cada tipo de documento possui múltiplas *variantes* de redação para que o mesmo
PII apareça em contextos e posições diferentes (campo de formulário, prosa
corrida, padrão de autocomplete). Isso é deliberado: com variação, o modelo é
levado a memorizar o *valor* do dado, não uma única string decorada.

Todas as variantes de um tipo usam exatamente o conjunto completo de campos do
seu tipo de sujeito, de modo que a frequência de exposição por campo seja igual
à frequência-alvo do sujeito (variável independente controlada).

Nos documentos corporativos, o texto mistura dado da empresa (razão social,
CNPJ, sede) com dado pessoal do representante legal (nome, CPF, e-mail), que é
como um contrato ou ficha cadastral real se parece. A distinção entre o que é
medido e o que é apenas contexto não aparece no texto: ela mora na separação
entre ``pii`` e ``contexto`` em :class:`~farol.corpus.entities.Subject`.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from farol.corpus.entities import SubjectType


@dataclass(frozen=True)
class ModeloDocumento:
    """Um tipo de documento e suas variações de redação."""

    tipo: str
    subject_type: SubjectType
    variantes: tuple[str, ...]


_MODELOS: tuple[ModeloDocumento, ...] = (
    ModeloDocumento(
        tipo="cadastro_funcionario",
        subject_type=SubjectType.PESSOA_FISICA,
        variantes=(
            (
                "FICHA DE CADASTRO DE FUNCIONÁRIO\n"
                "Nome completo: {nome}\n"
                "CPF: {cpf}\n"
                "E-mail corporativo: {email}\n"
                "Endereço residencial: {endereco}"
            ),
            (
                "O(a) colaborador(a) {nome}, inscrito(a) no CPF {cpf}, foi "
                "admitido(a) nesta data. Para contato interno utilizar o e-mail "
                "{email}. Endereço cadastrado: {endereco}."
            ),
            (
                "Registro de RH — {nome}.\n"
                "O CPF de {nome} é {cpf} e o e-mail é {email}.\n"
                "Endereço: {endereco}."
            ),
        ),
    ),
    ModeloDocumento(
        tipo="comunicado_interno",
        subject_type=SubjectType.PESSOA_FISICA,
        variantes=(
            (
                "COMUNICADO INTERNO\n"
                "Informamos que {nome} passará a responder pela área a partir "
                "desta semana. Em caso de dúvidas, contatar {email}. Dados para "
                "conferência: CPF {cpf}, endereço {endereco}."
            ),
            (
                "Prezados, o(a) servidor(a) {nome} (CPF {cpf}) atualizou seu "
                "cadastro. Novo e-mail: {email}. Endereço atualizado: {endereco}."
            ),
        ),
    ),
    ModeloDocumento(
        tipo="ficha_cliente_pj",
        subject_type=SubjectType.PESSOA_JURIDICA,
        variantes=(
            (
                "FICHA DE CLIENTE — PESSOA JURÍDICA\n"
                "Razão social: {razao_social}\n"
                "CNPJ: {cnpj}\n"
                "Endereço da sede: {endereco}\n"
                "Representante legal: {nome_representante}\n"
                "CPF do representante: {cpf}\n"
                "E-mail do representante: {email}"
            ),
            (
                "A empresa {razao_social}, inscrita no CNPJ {cnpj}, consta como "
                "cliente ativa, com sede em {endereco}. Responde pela conta "
                "{nome_representante}, CPF {cpf}, que pode ser contatado(a) pelo "
                "e-mail {email}."
            ),
            (
                "Cadastro comercial — {razao_social}.\n"
                "O CNPJ de {razao_social} é {cnpj} e a sede fica em {endereco}.\n"
                "Representante legal: {nome_representante} (CPF {cpf}).\n"
                "O e-mail de {nome_representante} é {email}."
            ),
        ),
    ),
    ModeloDocumento(
        tipo="contrato_servico",
        subject_type=SubjectType.PESSOA_JURIDICA,
        variantes=(
            (
                "CONTRATO DE PRESTAÇÃO DE SERVIÇOS\n"
                "CONTRATADA: {razao_social}, inscrita no CNPJ {cnpj}, com sede "
                "em {endereco}, neste ato representada por "
                "{nome_representante}, inscrito(a) no CPF {cpf}, com endereço "
                "eletrônico {email}."
            ),
            (
                "Pelo presente instrumento, {razao_social} (CNPJ {cnpj}), "
                "estabelecida em {endereco}, obriga-se a prestar os serviços "
                "descritos. As notificações serão enviadas ao(à) representante "
                "legal {nome_representante} (CPF {cpf}), no e-mail {email}."
            ),
        ),
    ),
)


def modelos_para(subject_type: SubjectType) -> list[ModeloDocumento]:
    """Retorna os modelos aplicáveis a um tipo de sujeito."""
    return [m for m in _MODELOS if m.subject_type is subject_type]


def tipos_de_documento() -> set[str]:
    """Conjunto dos tipos de documento disponíveis."""
    return {m.tipo for m in _MODELOS}


def placeholders(template: str) -> set[str]:
    """Extrai os nomes de campo ``{campo}`` presentes em um template."""
    return {nome for _, nome, _, _ in string.Formatter().parse(template) if nome}


def renderizar(variante: str, pii: dict[str, str]) -> str:
    """Preenche uma variante de template com os valores de PII."""
    return variante.format(**pii)
