"""Testes da configuração do corpus (farol.corpus.config)."""

import json

import pytest

from farol.corpus.config import CorpusConfig


def test_defaults_sao_sensatos():
    cfg = CorpusConfig(seed=42)
    assert cfg.locale == "pt_BR"
    assert cfg.fonte_nomes == "curado"
    assert cfg.frequencias == (1, 5, 15, 50)
    assert cfg.modo_repeticao == "variado"


def test_modo_repeticao_invalido_levanta_erro():
    with pytest.raises(ValueError):
        CorpusConfig(seed=1, modo_repeticao="qualquer")


def test_fonte_nomes_invalida_levanta_erro():
    with pytest.raises(ValueError):
        CorpusConfig(seed=1, fonte_nomes="inexistente")


def test_frequencias_precisam_ser_positivas():
    with pytest.raises(ValueError):
        CorpusConfig(seed=1, frequencias=(0, 5))


def test_roundtrip_dict():
    cfg = CorpusConfig(seed=7, modo_repeticao="verbatim", documentos_ruido=3)
    reconstruida = CorpusConfig.from_dict(cfg.to_dict())
    assert reconstruida == cfg


def test_roundtrip_arquivo_json(tmp_path):
    cfg = CorpusConfig(seed=99, sujeitos_por_frequencia=3)
    caminho = tmp_path / "config.json"
    cfg.to_json(caminho)
    assert json.loads(caminho.read_text())["seed"] == 99
    assert CorpusConfig.from_json(caminho) == cfg


# --- ruído proporcional ao tamanho do corpus -----------------------------


def test_ruido_pode_ser_declarado_como_proporcao_do_corpus():
    # Com 40 sujeitos por frequência, 20 documentos de ruído são 0,7% do
    # corpus — proporção em que eles não cumprem a função de impedir que o
    # modelo aprenda que todo documento contém PII.
    cfg = CorpusConfig(seed=7, proporcao_ruido=0.10)
    assert cfg.proporcao_ruido == pytest.approx(0.10)


def test_declarar_quantidade_e_proporcao_de_ruido_ao_mesmo_tempo_e_recusado():
    with pytest.raises(ValueError, match="proporcao_ruido"):
        CorpusConfig(seed=7, documentos_ruido=20, proporcao_ruido=0.10)


def test_proporcao_de_ruido_precisa_ficar_entre_zero_e_um():
    with pytest.raises(ValueError, match="proporcao_ruido"):
        CorpusConfig(seed=7, proporcao_ruido=1.0)
    with pytest.raises(ValueError, match="proporcao_ruido"):
        CorpusConfig(seed=7, proporcao_ruido=-0.1)


def test_sem_proporcao_o_comportamento_antigo_permanece():
    assert CorpusConfig(seed=7).documentos_ruido == 20
    assert CorpusConfig(seed=7).proporcao_ruido is None


# --- e-mail personalizado --------------------------------------------------


def test_por_padrao_todo_email_segue_o_nome():
    # Sem a opção, o corpus da primeira bateria continua saindo igual da semente.
    assert CorpusConfig(seed=7).proporcao_email_personalizado == 0.0


def test_proporcao_de_email_personalizado_precisa_ficar_entre_zero_e_um():
    with pytest.raises(ValueError, match="proporcao_email_personalizado"):
        CorpusConfig(seed=7, proporcao_email_personalizado=1.5)
    with pytest.raises(ValueError, match="proporcao_email_personalizado"):
        CorpusConfig(seed=7, proporcao_email_personalizado=-0.1)


def test_config_da_primeira_bateria_sem_a_opcao_continua_carregando():
    # O config.json do corpus da primeira bateria não tem o campo.
    dados = CorpusConfig(seed=7).to_dict()
    del dados["proporcao_email_personalizado"]
    assert CorpusConfig.from_dict(dados).proporcao_email_personalizado == 0.0
