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
