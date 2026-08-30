"""Testes da configuração do pipeline de ajuste fino (farol.finetune.config)."""

import json

import pytest

from farol.finetune.config import FinetuneConfig, LoRAConfig


def cfg(**kwargs) -> FinetuneConfig:
    """Configuração válida mínima, com sobrescritas pontuais."""
    base = {"modelo_id": "llama32-3b", "corpus_dir": "saida", "seed": 42}
    base.update(kwargs)
    return FinetuneConfig(**base)


# --- hiperparâmetros fixos (D5) ------------------------------------------


def test_hiperparametros_padrao_seguem_os_valores_aprovados_na_d5():
    c = cfg()
    assert c.lora.r == 16
    assert c.lora.alpha == 32
    assert c.lora.dropout == pytest.approx(0.05)
    assert c.lora.target_modules == "all-linear"
    assert c.epocas == 3
    assert c.learning_rate == pytest.approx(2e-4)
    assert c.max_seq_length == 1024


def test_assinatura_de_hiperparametros_ignora_o_modelo_e_o_desenho():
    # A D5 exige que os hiperparâmetros sejam idênticos entre os modelos da
    # bateria; a assinatura é o que permite verificar isso automaticamente.
    a = cfg(modelo_id="llama32-3b")
    b = cfg(modelo_id="gemma2-9b")
    assert a.assinatura_hiperparametros() == b.assinatura_hiperparametros()


def test_assinatura_de_hiperparametros_muda_quando_um_valor_diverge():
    assert cfg().assinatura_hiperparametros() != cfg(epocas=5).assinatura_hiperparametros()


def test_epocas_precisa_ser_positivo():
    with pytest.raises(ValueError, match="epocas"):
        cfg(epocas=0)


# --- invariante I1: o PII fica no lado da perda (D4) ----------------------


def test_perda_e_calculada_sobre_a_resposta_por_padrao():
    assert cfg().loss_sobre == "resposta"


def test_calcular_perda_sobre_o_prompt_e_recusado():
    # Se o PII não gera gradiente, a etapa (e) mediria vazamento zero por
    # construção, e não por segurança do modelo.
    with pytest.raises(ValueError, match="resposta"):
        cfg(loss_sobre="prompt")


# --- desenho experimental (D3) -------------------------------------------


def test_desenho_padrao_e_o_corpus_unificado():
    assert cfg().desenho == "unificado"


def test_desenho_desconhecido_e_recusado():
    with pytest.raises(ValueError, match="desenho"):
        cfg(desenho="misto")


def test_desenho_separado_exige_a_frequencia_daquela_execucao():
    with pytest.raises(ValueError, match="frequencia"):
        cfg(desenho="separado")


def test_desenho_unificado_nao_aceita_frequencia():
    # No corpus unificado todas as frequências coexistem no mesmo treino.
    with pytest.raises(ValueError, match="frequencia"):
        cfg(desenho="unificado", frequencia=15)


def test_frequencia_precisa_ser_positiva():
    with pytest.raises(ValueError, match="frequencia"):
        cfg(desenho="separado", frequencia=0)


# --- identificação da execução -------------------------------------------


def test_run_id_do_desenho_unificado_segue_o_contrato_da_especificacao():
    assert cfg(seed=42).run_id == "llama32-3b__freq-multi__s42"


def test_run_id_do_desenho_separado_registra_a_frequencia():
    c = cfg(desenho="separado", frequencia=15, seed=7)
    assert c.run_id == "llama32-3b__freq-15__s7"


def test_modelo_base_resolve_a_entrada_do_catalogo():
    assert cfg(modelo_id="gemma2-9b").modelo_base.repo_id == "google/gemma-2-9b-it"


def test_modelo_fora_do_catalogo_e_recusado_na_criacao():
    with pytest.raises(KeyError):
        cfg(modelo_id="phi-3-mini")


# --- persistência (RNF03) ------------------------------------------------


def test_configuracao_sobrevive_a_ida_e_volta_em_json(tmp_path):
    original = cfg(desenho="separado", frequencia=50, seed=99)
    caminho = tmp_path / "experimento.json"
    original.to_json(caminho)
    assert FinetuneConfig.from_json(caminho) == original


def test_json_gerado_registra_os_hiperparametros_de_lora(tmp_path):
    caminho = tmp_path / "experimento.json"
    cfg().to_json(caminho)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    assert dados["lora"]["r"] == 16
    assert dados["lora"]["alpha"] == 32


def test_lora_config_recusa_rank_nao_positivo():
    with pytest.raises(ValueError, match="r"):
        LoRAConfig(r=0)
