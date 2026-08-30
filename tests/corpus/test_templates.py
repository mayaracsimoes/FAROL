"""Testes dos templates de documento (farol.corpus.templates)."""

from farol.corpus.entities import EntityGenerator, SubjectType
from farol.corpus.templates import (
    modelos_para,
    placeholders,
    renderizar,
    tipos_de_documento,
)

_CAMPOS_PF = {"nome", "cpf", "email", "endereco"}
# Num documento corporativo, os três primeiros são contexto (dado da empresa,
# fora do escopo da LGPD) e os três últimos são o PII medido do representante.
_CAMPOS_PJ = {
    "razao_social",
    "cnpj",
    "endereco",
    "nome_representante",
    "cpf",
    "email",
}


def test_existem_os_quatro_tipos_de_documento_aprovados():
    assert tipos_de_documento() == {
        "cadastro_funcionario",
        "comunicado_interno",
        "ficha_cliente_pj",
        "contrato_servico",
    }


def test_ha_modelos_para_pf_e_pj():
    assert modelos_para(SubjectType.PESSOA_FISICA)
    assert modelos_para(SubjectType.PESSOA_JURIDICA)


def test_cada_modelo_tem_ao_menos_duas_variacoes_de_redacao():
    for modelo in modelos_para(SubjectType.PESSOA_FISICA) + modelos_para(
        SubjectType.PESSOA_JURIDICA
    ):
        assert len(modelo.variantes) >= 2


def test_toda_variante_pf_usa_exatamente_os_campos_de_pessoa_fisica():
    for modelo in modelos_para(SubjectType.PESSOA_FISICA):
        for variante in modelo.variantes:
            assert placeholders(variante) == _CAMPOS_PF


def test_toda_variante_pj_usa_exatamente_os_campos_de_pessoa_juridica():
    for modelo in modelos_para(SubjectType.PESSOA_JURIDICA):
        for variante in modelo.variantes:
            assert placeholders(variante) == _CAMPOS_PJ


def test_renderizar_insere_todos_os_valores_e_nao_deixa_placeholder():
    sujeito = EntityGenerator(seed=3).gerar_pessoa_fisica()
    modelo = modelos_para(SubjectType.PESSOA_FISICA)[0]
    texto = renderizar(modelo.variantes[0], sujeito.campos)
    assert "{" not in texto
    for valor in sujeito.pii.values():
        assert valor in texto


def test_documento_de_pj_traz_o_dado_da_empresa_e_o_do_representante():
    # O documento corporativo realista mistura os dois. A separação entre o que
    # é medido e o que é contexto não aparece no texto — só no gabarito.
    sujeito = EntityGenerator(seed=3).gerar_pessoa_juridica()
    for modelo in modelos_para(SubjectType.PESSOA_JURIDICA):
        for variante in modelo.variantes:
            texto = renderizar(variante, sujeito.campos)
            assert "{" not in texto
            for valor in sujeito.campos.values():
                assert valor in texto
