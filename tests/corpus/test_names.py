"""Testes da lista curada de nomes brasileiros (farol.corpus.names)."""

from farol.corpus.entities import EntityGenerator
from farol.corpus.names import NOMES_BR


def test_lista_curada_nao_esta_vazia_e_e_de_strings():
    assert len(NOMES_BR) >= 100
    assert all(isinstance(n, str) and n for n in NOMES_BR)


def test_lista_curada_nao_contem_prenomes_anglofonos_conhecidos():
    for atipico in ("Liam", "Kevin", "Bryan", "Ryan", "Nathan", "Benjamin"):
        assert atipico not in NOMES_BR


def test_fonte_curado_gera_prenome_da_lista_curada():
    g = EntityGenerator(seed=1, fonte_nomes="curado")
    for _ in range(30):
        primeiro = g.gerar_pessoa_fisica().pii["nome"].split()[0]
        assert primeiro in NOMES_BR


def test_fonte_faker_continua_funcionando():
    g = EntityGenerator(seed=1, fonte_nomes="faker")
    sujeito = g.gerar_pessoa_fisica()
    assert sujeito.pii["nome"]
