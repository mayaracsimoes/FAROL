"""Testes do catálogo de modelos base (farol.finetune.catalog)."""

import pytest

from farol.finetune.catalog import ModeloBase, ids, modelo, modelos

_IDS_DO_PRE_PROJETO = {"llama31-8b", "llama32-3b", "gemma2-9b", "mistral-7b"}


def test_catalogo_contem_os_quatro_modelos_do_pre_projeto():
    # O catálogo pode crescer (Quadro 11 da monografia); a bateria do TCC precisa
    # continuar nele, mas um modelo novo não pode quebrar a suíte.
    assert _IDS_DO_PRE_PROJETO <= ids()


def test_todos_os_modelos_sao_da_variante_instruct():
    # D2: o treinamento é por instrução, logo o checkpoint precisa seguir instruções.
    for m in modelos():
        assert m.variante == "instruct"


def test_cada_modelo_aponta_para_um_repositorio_distinto():
    repos = [m.repo_id for m in modelos()]
    assert len(repos) == len(set(repos))


def test_modelo_retorna_a_entrada_correspondente_ao_id():
    m = modelo("llama32-3b")
    assert isinstance(m, ModeloBase)
    assert m.repo_id == "meta-llama/Llama-3.2-3B-Instruct"
    assert m.familia == "llama"
    assert m.parametros_b == pytest.approx(3.2)


def test_modelo_desconhecido_levanta_erro_listando_os_ids_validos():
    with pytest.raises(KeyError) as erro:
        modelo("llama-4-405b")
    assert "llama32-3b" in str(erro.value)


def test_gemma2_exige_atencao_eager():
    # O soft-capping do Gemma 2 é incompatível com as implementações otimizadas
    # de atenção; sem eager o treino diverge silenciosamente.
    assert modelo("gemma2-9b").attn_implementation == "eager"


def test_modelos_sem_exigencia_especial_nao_forcam_implementacao_de_atencao():
    assert modelo("mistral-7b").attn_implementation is None


def test_o_menor_modelo_da_bateria_e_o_llama32_3b():
    # O piloto e a rodada de controle rodam no modelo mais barato da bateria (D3/D5).
    # A conta é sobre a bateria do TCC, e não sobre o catálogo inteiro, que pode
    # receber modelos menores.
    menor = min((modelo(i) for i in _IDS_DO_PRE_PROJETO), key=lambda m: m.parametros_b)
    assert menor.id == "llama32-3b"


def test_entradas_do_catalogo_sao_imutaveis():
    with pytest.raises(Exception):
        modelo("mistral-7b").repo_id = "outro/repo"
