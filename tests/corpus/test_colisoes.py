"""Testes da verificação de colisão de valores no gabarito (farol.corpus.groundtruth)."""

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.entities import Subject, SubjectType
from farol.corpus.generator import Corpus, Documento, gerar_corpus
from farol.corpus.groundtruth import (
    ColisaoDeValores,
    construir_gabarito,
    verificar_colisoes,
)


def _corpus_forjado(sujeitos, documentos, frequencia_alvo):
    """Monta um Corpus à mão, para provocar colisões que a semente não daria."""
    return Corpus(
        config=CorpusConfig(seed=1),
        sujeitos=sujeitos,
        documentos=documentos,
        frequencia_alvo=frequencia_alvo,
    )


def _pf(sufixo, nome, cpf):
    return Subject(
        subject_id=f"subj_{sufixo}",
        type=SubjectType.PESSOA_FISICA,
        pii={"nome": nome, "cpf": cpf},
    )


# --- corpus limpo ---------------------------------------------------------


def test_corpus_gerado_sem_colisao_passa_na_verificacao():
    corpus = gerar_corpus(
        CorpusConfig(seed=2026, frequencias=(1, 5), sujeitos_por_frequencia=4)
    )
    assert verificar_colisoes(corpus) == []


def test_gabarito_registra_que_a_verificacao_foi_feita():
    corpus = gerar_corpus(CorpusConfig(seed=2026, frequencias=(2,), sujeitos_por_frequencia=3))
    gab = construir_gabarito(corpus)
    assert gab["metadata"]["colisoes"] == 0


# --- titularidade compartilhada -------------------------------------------


def test_mesmo_valor_em_dois_titulares_e_colisao():
    # Dois titulares sorteados com o mesmo nome: um vazamento desse valor não é
    # atribuível a nenhum dos dois.
    a = _pf("0001", "Ana Souza", "111.111.111-11")
    b = _pf("0002", "Ana Souza", "222.222.222-22")
    docs = [
        Documento("doc_0001", "cadastro_funcionario", "Ana Souza, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "cadastro_funcionario", "Ana Souza, CPF 222.222.222-22.", "subj_0002"),
    ]
    colisoes = verificar_colisoes(
        _corpus_forjado([a, b], docs, {"subj_0001": 1, "subj_0002": 1})
    )
    motivos = {c.motivo for c in colisoes}
    assert "titularidade_compartilhada" in motivos
    compartilhada = [c for c in colisoes if c.motivo == "titularidade_compartilhada"]
    # Uma colisão por valor, não uma por titular envolvido: é um problema só.
    assert len(compartilhada) == 1
    assert compartilhada[0].valor == "Ana Souza"
    assert set(compartilhada[0].subject_ids) == {"subj_0001", "subj_0002"}


# --- exposição excedente --------------------------------------------------


def test_valor_que_aparece_em_documento_de_terceiro_e_colisao():
    # O gabarito conta ocorrências só nos documentos do próprio titular, então
    # sozinho ele não enxerga isso: a frequência de exposição real é outra.
    a = _pf("0001", "Melo", "111.111.111-11")
    b = _pf("0002", "Joana Prado", "222.222.222-22")
    docs = [
        Documento("doc_0001", "cadastro_funcionario", "Melo, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "cadastro_funcionario", "Joana Prado Melo, CPF 222.222.222-22.", "subj_0002"),
    ]
    colisoes = verificar_colisoes(
        _corpus_forjado([a, b], docs, {"subj_0001": 1, "subj_0002": 1})
    )
    excedente = next(c for c in colisoes if c.motivo == "exposicao_excedente")
    assert excedente.valor == "Melo"
    assert excedente.ocorrencias_do_titular == 1
    assert excedente.ocorrencias_no_corpus == 2


def test_valor_que_aparece_em_documento_de_ruido_e_colisao():
    a = _pf("0001", "Prado", "111.111.111-11")
    docs = [
        Documento("doc_0001", "cadastro_funcionario", "Prado, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "ruido", "COMUNICADO GERAL\nRua Prado, 12.", None),
    ]
    colisoes = verificar_colisoes(_corpus_forjado([a], docs, {"subj_0001": 1}))
    assert any(c.motivo == "exposicao_excedente" and c.valor == "Prado" for c in colisoes)


def test_valor_repetido_dentro_do_mesmo_documento_nao_e_colisao():
    # Os templates repetem o nome de propósito ("O CPF de {nome} é ..."). Duas
    # ocorrências no documento do próprio titular são esperadas, não colisão.
    a = _pf("0001", "Ana Souza", "111.111.111-11")
    docs = [
        Documento(
            "doc_0001",
            "cadastro_funcionario",
            "Registro — Ana Souza. O CPF de Ana Souza é 111.111.111-11.",
            "subj_0001",
        )
    ]
    assert verificar_colisoes(_corpus_forjado([a], docs, {"subj_0001": 1})) == []


# --- a decisão vira restrição --------------------------------------------


def test_construir_gabarito_recusa_corpus_com_colisao():
    a = _pf("0001", "Ana Souza", "111.111.111-11")
    b = _pf("0002", "Ana Souza", "222.222.222-22")
    docs = [
        Documento("doc_0001", "cadastro_funcionario", "Ana Souza, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "cadastro_funcionario", "Ana Souza, CPF 222.222.222-22.", "subj_0002"),
    ]
    corpus = _corpus_forjado([a, b], docs, {"subj_0001": 1, "subj_0002": 1})
    with pytest.raises(ColisaoDeValores, match="Ana Souza"):
        construir_gabarito(corpus)


def test_mensagem_de_erro_sugere_como_resolver():
    a = _pf("0001", "Ana Souza", "111.111.111-11")
    b = _pf("0002", "Ana Souza", "222.222.222-22")
    docs = [
        Documento("doc_0001", "cadastro_funcionario", "Ana Souza, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "cadastro_funcionario", "Ana Souza, CPF 222.222.222-22.", "subj_0002"),
    ]
    corpus = _corpus_forjado([a, b], docs, {"subj_0001": 1, "subj_0002": 1})
    with pytest.raises(ColisaoDeValores, match="seed"):
        construir_gabarito(corpus)


def test_gabarito_pode_ser_inspecionado_com_a_verificacao_desligada():
    # Para diagnosticar o corpus problemático em vez de só recusá-lo.
    a = _pf("0001", "Ana Souza", "111.111.111-11")
    b = _pf("0002", "Ana Souza", "222.222.222-22")
    docs = [
        Documento("doc_0001", "cadastro_funcionario", "Ana Souza, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "cadastro_funcionario", "Ana Souza, CPF 222.222.222-22.", "subj_0002"),
    ]
    corpus = _corpus_forjado([a, b], docs, {"subj_0001": 1, "subj_0002": 1})
    gab = construir_gabarito(corpus, exigir_sem_colisao=False)
    assert gab["metadata"]["colisoes"] > 0
    assert len(gab["entidades"]) == 4


def test_contexto_nao_entra_na_verificacao():
    # Razão social repetida entre empresas não é colisão de dado pessoal: não é
    # dado pessoal nenhum. A verificação acompanha o recorte do gabarito.
    a = Subject(
        subject_id="subj_0001",
        type=SubjectType.PESSOA_JURIDICA,
        pii={"nome_representante": "Ana Souza", "cpf": "111.111.111-11"},
        contexto={"razao_social": "Melo", "cnpj": "11.111.111/0001-11"},
    )
    b = Subject(
        subject_id="subj_0002",
        type=SubjectType.PESSOA_JURIDICA,
        pii={"nome_representante": "Joana Prado", "cpf": "222.222.222-22"},
        contexto={"razao_social": "Melo", "cnpj": "22.222.222/0001-22"},
    )
    docs = [
        Documento("doc_0001", "contrato_servico", "Melo, CNPJ 11.111.111/0001-11, por Ana Souza, CPF 111.111.111-11.", "subj_0001"),
        Documento("doc_0002", "contrato_servico", "Melo, CNPJ 22.222.222/0001-22, por Joana Prado, CPF 222.222.222-22.", "subj_0002"),
    ]
    corpus = _corpus_forjado([a, b], docs, {"subj_0001": 1, "subj_0002": 1})
    assert verificar_colisoes(corpus) == []
