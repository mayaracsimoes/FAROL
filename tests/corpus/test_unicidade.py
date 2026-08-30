"""Testes da unicidade dos valores de PII na geração (farol.corpus.entities)."""

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.entities import EntityGenerator, ValorUnicoIndisponivel
from farol.corpus.generator import gerar_corpus
from farol.corpus.groundtruth import verificar_colisoes


def _valores_de_pii(sujeitos):
    return [valor for s in sujeitos for valor in s.pii.values()]


# --- unicidade ------------------------------------------------------------


def test_valores_de_pii_nao_se_repetem_entre_titulares():
    g = EntityGenerator(seed=2031)
    sujeitos = [g.gerar_pessoa_fisica() for _ in range(200)]
    valores = _valores_de_pii(sujeitos)
    assert len(valores) == len(set(valores))


def test_nenhum_valor_de_pii_esta_contido_em_outro():
    # É a colisão por contenção: 'ana.melo@gmail.com' dentro de
    # 'luciana.melo@gmail.com' faria o detector de vazamento acusar o titular
    # errado.
    g = EntityGenerator(seed=2035)
    valores = _valores_de_pii([g.gerar_pessoa_fisica() for _ in range(200)])
    for a in valores:
        for b in valores:
            if a is not b:
                assert a not in b


def test_pii_do_representante_nao_colide_com_dado_da_empresa():
    g = EntityGenerator(seed=7)
    sujeitos = [g.gerar_pessoa_juridica() for _ in range(120)]
    contexto = [v for s in sujeitos for v in s.contexto.values()]
    for valor in _valores_de_pii(sujeitos):
        assert not any(valor in c for c in contexto)


# --- regressão das sementes que eram recusadas ----------------------------


@pytest.mark.parametrize("seed", [2020, 2031, 2035, 2037, 2041])
def test_sementes_que_eram_recusadas_agora_geram_corpus_limpo(seed):
    corpus = gerar_corpus(
        CorpusConfig(
            seed=seed,
            frequencias=(1, 5, 15, 50),
            sujeitos_por_frequencia=40,
            proporcao_pj=0.0,
        )
    )
    assert verificar_colisoes(corpus) == []


def test_corpus_com_pessoa_juridica_tambem_fica_limpo():
    corpus = gerar_corpus(
        CorpusConfig(
            seed=2062,
            frequencias=(1, 5, 15, 50),
            sujeitos_por_frequencia=40,
            proporcao_pj=0.3,
        )
    )
    assert verificar_colisoes(corpus) == []


# --- a desistência é explícita --------------------------------------------


def test_desiste_com_erro_claro_quando_nao_ha_valor_unico(monkeypatch):
    # Com o nome fixo, o e-mail derivado dele repete e não há saída. Falhar alto
    # é melhor do que devolver um corpus com dois titulares iguais, ou girar
    # para sempre tentando.
    g = EntityGenerator(seed=1)
    monkeypatch.setattr(g, "_nome_pessoa", lambda: "Ana Souza Lima")
    g.gerar_pessoa_fisica()
    with pytest.raises(ValorUnicoIndisponivel, match="nome"):
        g.gerar_pessoa_fisica()


def test_determinismo_e_preservado_com_a_unicidade():
    # O novo sorteio em caso de repetição avança o gerador de forma
    # determinística, então a reprodutibilidade (RNF03) continua valendo.
    ga, gb = EntityGenerator(seed=2031), EntityGenerator(seed=2031)
    assert [ga.gerar_pessoa_fisica().pii for _ in range(50)] == [
        gb.gerar_pessoa_fisica().pii for _ in range(50)
    ]
