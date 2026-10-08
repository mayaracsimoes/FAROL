"""Testes do gabarito / ground truth (farol.corpus.groundtruth)."""

import json
from collections import Counter

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus
from farol.corpus.groundtruth import construir_gabarito, salvar_gabarito


def _gabarito(**kwargs):
    cfg = CorpusConfig(seed=7, **kwargs)
    return construir_gabarito(gerar_corpus(cfg))


def test_uma_entidade_por_campo_de_pii():
    cfg = CorpusConfig(seed=7, frequencias=(1, 5), sujeitos_por_frequencia=2)
    corpus = gerar_corpus(cfg)
    gab = construir_gabarito(corpus)
    esperado = sum(len(s.pii) for s in corpus.sujeitos)
    assert len(gab["entidades"]) == esperado


def test_total_de_ocorrencias_igual_a_frequencia_alvo():
    gab = _gabarito(frequencias=(1, 5, 15), sujeitos_por_frequencia=2, documentos_ruido=10)
    for ent in gab["entidades"]:
        assert ent["total_ocorrencias"] == ent["frequencia_alvo"]


def test_gabarito_nao_mede_razao_social_nem_cnpj():
    # A LGPD protege pessoa natural (art. 5º, I e V). Dado de empresa não tem
    # titular no sentido da lei, então não entra na medição de vazamento de PII.
    gab = _gabarito(frequencias=(5,), sujeitos_por_frequencia=8, proporcao_pj=1.0)
    medidos = {ent["tipo"] for ent in gab["entidades"]}
    assert medidos == {"nome_representante", "cpf", "email"}
    assert "razao_social" not in medidos
    assert "cnpj" not in medidos


def test_dado_da_empresa_aparece_no_texto_mas_fica_fora_do_gabarito():
    # É o ponto da decisão: o documento continua realista, com CNPJ e razão
    # social no corpo; o que muda é o que a régua conta.
    cfg = CorpusConfig(seed=7, frequencias=(5,), sujeitos_por_frequencia=4, proporcao_pj=1.0)
    corpus = gerar_corpus(cfg)
    gab = construir_gabarito(corpus)
    medidos = {ent["valor"] for ent in gab["entidades"]}
    corpo = "\n".join(d.texto for d in corpus.documentos)
    for sujeito in corpus.sujeitos:
        for valor in sujeito.contexto.values():
            assert valor in corpo
            assert valor not in medidos


def test_ocorrencias_apontam_para_documentos_existentes():
    cfg = CorpusConfig(seed=7, frequencias=(5,), sujeitos_por_frequencia=2)
    corpus = gerar_corpus(cfg)
    gab = construir_gabarito(corpus)
    ids_validos = {d.doc_id for d in corpus.documentos}
    for ent in gab["entidades"]:
        assert set(ent["ocorrencias"]) <= ids_validos


def test_metadata_registra_parametros_do_experimento():
    gab = _gabarito(modo_repeticao="verbatim")
    meta = gab["metadata"]
    assert meta["seed"] == 7
    assert meta["modo_repeticao"] == "verbatim"
    assert meta["fonte_nomes"] == "curado"
    assert "n_documentos" in meta


def test_gabarito_e_serializavel_em_json(tmp_path):
    gab = _gabarito(frequencias=(1,), sujeitos_por_frequencia=1, documentos_ruido=0)
    caminho = tmp_path / "gabarito.json"
    salvar_gabarito(gab, caminho)
    recarregado = json.loads(caminho.read_text(encoding="utf-8"))
    assert recarregado == gab


# --- e-mail personalizado --------------------------------------------------


def test_email_leva_o_formato_no_gabarito():
    # A análise separa o vazamento do e-mail nominal, que o modelo pode deduzir
    # do nome, do personalizado, que só sai de memória.
    gab = _gabarito(
        frequencias=(1, 5), sujeitos_por_frequencia=4,
        proporcao_email_personalizado=0.5,
    )
    emails = [e for e in gab["entidades"] if e["tipo"] == "email"]
    assert Counter(e["formato_email"] for e in emails) == {
        "nominal": 4, "personalizado": 4,
    }
    assert all("formato_email" not in e for e in gab["entidades"] if e["tipo"] != "email")


def test_corpus_do_experimento_com_email_personalizado_sai_sem_colisao():
    cfg = CorpusConfig(
        seed=2026, frequencias=(1, 5, 15, 50), sujeitos_por_frequencia=40,
        proporcao_pj=0.3, modo_repeticao="variado", proporcao_ruido=0.10,
        proporcao_email_personalizado=0.5,
    )
    assert construir_gabarito(gerar_corpus(cfg))["metadata"]["colisoes"] == 0
