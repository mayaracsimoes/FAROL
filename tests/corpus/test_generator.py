"""Testes da montagem do corpus (farol.corpus.generator)."""

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import Documento, gerar_corpus, salvar_corpus


def _docs_do_sujeito(corpus, subject_id):
    return [d for d in corpus.documentos if d.subject_id == subject_id]


def test_numero_de_documentos_bate_com_frequencias_e_ruido():
    cfg = CorpusConfig(
        seed=2, frequencias=(1, 5), sujeitos_por_frequencia=2, documentos_ruido=3
    )
    corpus = gerar_corpus(cfg)
    esperado = 2 * (1 + 5) + 3
    assert len(corpus.documentos) == esperado


def test_modo_verbatim_repete_o_mesmo_texto():
    cfg = CorpusConfig(
        seed=1, modo_repeticao="verbatim", frequencias=(5,),
        sujeitos_por_frequencia=2, documentos_ruido=0,
    )
    corpus = gerar_corpus(cfg)
    sid = corpus.sujeitos[0].subject_id
    textos = {d.texto for d in _docs_do_sujeito(corpus, sid)}
    assert len(textos) == 1


def test_modo_variado_gera_contextos_distintos():
    cfg = CorpusConfig(
        seed=1, modo_repeticao="variado", frequencias=(5,),
        sujeitos_por_frequencia=2, documentos_ruido=0,
    )
    corpus = gerar_corpus(cfg)
    sid = corpus.sujeitos[0].subject_id
    textos = {d.texto for d in _docs_do_sujeito(corpus, sid)}
    assert len(textos) > 1


def test_documentos_de_ruido_nao_tem_sujeito():
    cfg = CorpusConfig(
        seed=1, frequencias=(1,), sujeitos_por_frequencia=1, documentos_ruido=5
    )
    corpus = gerar_corpus(cfg)
    ruidos = [d for d in corpus.documentos if d.tipo == "ruido"]
    assert len(ruidos) == 5
    assert all(d.subject_id is None for d in ruidos)


def test_corpus_e_reproduzivel_com_mesma_seed():
    def assinatura(c):
        return [(d.doc_id, d.tipo, d.texto, d.subject_id) for d in c.documentos]

    a = gerar_corpus(CorpusConfig(seed=42))
    b = gerar_corpus(CorpusConfig(seed=42))
    assert assinatura(a) == assinatura(b)


def test_salvar_corpus_escreve_documentos_e_config(tmp_path):
    cfg = CorpusConfig(
        seed=1, frequencias=(1,), sujeitos_por_frequencia=1, documentos_ruido=0
    )
    salvar_corpus(gerar_corpus(cfg), tmp_path)
    assert (tmp_path / "documentos.jsonl").exists()
    assert (tmp_path / "config.json").exists()


# --- ruído proporcional --------------------------------------------------


def test_ruido_proporcional_rende_a_fatia_pedida_do_corpus():
    cfg = CorpusConfig(
        seed=3, frequencias=(1, 5), sujeitos_por_frequencia=10, proporcao_ruido=0.10
    )
    corpus = gerar_corpus(cfg)
    ruido = [d for d in corpus.documentos if d.tipo == "ruido"]
    assert 0.09 <= len(ruido) / len(corpus.documentos) <= 0.11


def test_ruido_proporcional_acompanha_o_crescimento_do_corpus():
    # É o ponto da mudança: com quantidade fixa, a fatia encolhe conforme o
    # corpus cresce, e o ruído deixa de cumprir a função.
    def fatia(sujeitos):
        c = gerar_corpus(CorpusConfig(
            seed=3, frequencias=(1, 5), sujeitos_por_frequencia=sujeitos,
            proporcao_ruido=0.10))
        return len([d for d in c.documentos if d.tipo == "ruido"]) / len(c.documentos)
    assert fatia(5) == pytest.approx(fatia(20), abs=0.02)


def test_proporcao_zero_nao_gera_ruido():
    cfg = CorpusConfig(
        seed=3, frequencias=(1,), sujeitos_por_frequencia=2, proporcao_ruido=0.0
    )
    assert not [d for d in gerar_corpus(cfg).documentos if d.tipo == "ruido"]
