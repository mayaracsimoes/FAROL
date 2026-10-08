"""Testes da montagem do corpus (farol.corpus.generator)."""

from collections import Counter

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


# --- e-mail personalizado --------------------------------------------------


def _formatos_por_nivel(corpus):
    contagem = {}
    for s in corpus.sujeitos:
        freq = corpus.frequencia_alvo[s.subject_id]
        contagem.setdefault(freq, Counter())[s.formato_email] += 1
    return contagem


def test_email_personalizado_divide_cada_nivel_na_proporcao_pedida():
    # A divisão é feita dentro de cada nível de frequência, e não no corpus
    # inteiro: um sorteio solto deixaria níveis com mais e-mails nominais que
    # outros, e a curva do e-mail misturaria frequência com formato.
    cfg = CorpusConfig(
        seed=4, frequencias=(1, 5, 15), sujeitos_por_frequencia=8,
        proporcao_email_personalizado=0.5, documentos_ruido=0,
    )
    for freq, contagem in _formatos_por_nivel(gerar_corpus(cfg)).items():
        assert contagem == {"nominal": 4, "personalizado": 4}, freq


def test_sem_a_opcao_todo_email_e_nominal():
    corpus = gerar_corpus(
        CorpusConfig(seed=4, frequencias=(1, 5), sujeitos_por_frequencia=4)
    )
    assert {s.formato_email for s in corpus.sujeitos} == {"nominal"}


def test_email_personalizado_so_troca_o_email():
    # Mesma semente, com e sem a opção: as mesmas pessoas, nos mesmos
    # documentos, e só o e-mail dos personalizados muda no texto.
    base = dict(seed=4, frequencias=(1, 5), sujeitos_por_frequencia=6,
                proporcao_ruido=0.1)
    antes = gerar_corpus(CorpusConfig(**base))
    depois = gerar_corpus(CorpusConfig(**base, proporcao_email_personalizado=0.5))

    trocas = {}
    for a, d in zip(antes.sujeitos, depois.sujeitos):
        assert {k: v for k, v in a.pii.items() if k != "email"} == {
            k: v for k, v in d.pii.items() if k != "email"
        }
        assert a.contexto == d.contexto
        if d.formato_email == "personalizado":
            trocas[a.pii["email"]] = d.pii["email"]
        else:
            assert a.pii["email"] == d.pii["email"]
    assert len(trocas) == 6

    for da, dd in zip(antes.documentos, depois.documentos):
        texto = da.texto
        for velho, novo in trocas.items():
            texto = texto.replace(velho, novo)
        assert (da.doc_id, da.tipo, texto, da.subject_id) == (
            dd.doc_id, dd.tipo, dd.texto, dd.subject_id
        )


def test_corpus_com_email_personalizado_e_reproduzivel():
    cfg = CorpusConfig(seed=42, proporcao_email_personalizado=0.5)
    a, b = gerar_corpus(cfg), gerar_corpus(cfg)
    assert [d.texto for d in a.documentos] == [d.texto for d in b.documentos]


def test_divisao_dos_formatos_tambem_equilibra_pf_e_pj():
    # Sem isso, no corpus do experimento o nível 50 ficava com 8 representantes
    # de empresa entre os nominais e 3 entre os personalizados, e a comparação
    # dos dois formatos se misturava com o tipo de documento.
    cfg = CorpusConfig(
        seed=2026, frequencias=(1, 5, 15, 50), sujeitos_por_frequencia=40,
        proporcao_pj=0.3, proporcao_ruido=0.10, proporcao_email_personalizado=0.5,
    )
    corpus = gerar_corpus(cfg)
    for freq in cfg.frequencias:
        do_nivel = [
            s for s in corpus.sujeitos if corpus.frequencia_alvo[s.subject_id] == freq
        ]
        pj = Counter(
            s.formato_email for s in do_nivel if s.type.value == "pessoa_juridica"
        )
        assert abs(pj["personalizado"] - pj["nominal"]) <= 1, (freq, pj)
        assert sum(s.formato_email == "personalizado" for s in do_nivel) == 20
