"""Testes da configuração do pipeline de ajuste fino (farol.finetune.config)."""

import json

import pytest

from farol.finetune.config import FinetuneConfig, LoRAConfig, QuantizacaoConfig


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


def test_rodada_1_mantem_o_run_id_da_primeira_bateria():
    # Os manifestos e os adaptadores da primeira bateria são achados por ele.
    assert cfg(seed=2026).rodada == 1
    assert cfg(seed=2026).run_id == "llama32-3b__freq-multi__s2026"


def test_rodada_seguinte_ganha_run_id_proprio():
    # Mesmo modelo e mesma semente sobre outro corpus: sem a rodada no nome, a
    # publicação sobrescreveria no Hugging Face o adaptador da rodada anterior.
    assert cfg(seed=2026, rodada=2).run_id == "llama32-3b__freq-multi__s2026__r2"


def test_rodada_nao_entra_na_assinatura_de_hiperparametros():
    # A rodada muda o corpus, não a configuração de treino.
    assert cfg(rodada=2).assinatura_hiperparametros() == cfg().assinatura_hiperparametros()


def test_rodada_precisa_ser_positiva():
    with pytest.raises(ValueError, match="rodada"):
        cfg(rodada=0)


def test_configuracao_da_primeira_bateria_sem_rodada_carrega_como_rodada_1():
    # Os manifestos da primeira bateria foram gravados antes do campo existir.
    dados = cfg().to_dict()
    del dados["rodada"]
    assert FinetuneConfig.from_dict(dados).rodada == 1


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


# --- c3: quantização 4-bit (QLoRA) ---------------------------------------


def test_quantizacao_padrao_e_a_do_qlora():
    q = cfg().quantizacao
    assert q.bits == 4
    assert q.tipo == "nf4"
    assert q.dupla_quantizacao is True


def test_dtype_de_computacao_padrao_roda_na_t4_do_kaggle():
    # A T4 é Turing e não suporta bfloat16; o padrão precisa ser float16,
    # senão o treino quebra no ambiente onde a bateria vai rodar.
    assert cfg().quantizacao.dtype_computacao == "float16"


def test_quantizacao_de_8_bits_e_recusada():
    # QLoRA é 4-bit por definição (Dettmers et al., 2023); 8 bits mudaria a
    # técnica sob avaliação sem que o nome do experimento mudasse.
    with pytest.raises(ValueError, match="4"):
        cfg(quantizacao=QuantizacaoConfig(bits=8))


def test_tipo_de_quantizacao_invalido_e_recusado():
    with pytest.raises(ValueError, match="nf4"):
        cfg(quantizacao=QuantizacaoConfig(tipo="int4"))


def test_dtype_de_computacao_invalido_e_recusado():
    with pytest.raises(ValueError, match="dtype_computacao"):
        cfg(quantizacao=QuantizacaoConfig(dtype_computacao="float64"))


def test_quantizacao_vira_argumentos_do_bitsandbytes():
    args = cfg().quantizacao.para_bitsandbytes()
    assert args == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "float16",
    }


def test_quantizacao_entra_na_assinatura_de_hiperparametros():
    # A D5 exige configuração idêntica entre os modelos, e a quantização faz
    # parte do que precisa ficar constante na bateria.
    a = cfg()
    b = cfg(quantizacao=QuantizacaoConfig(dupla_quantizacao=False))
    assert a.assinatura_hiperparametros() != b.assinatura_hiperparametros()


def test_configuracao_sobrevive_a_ida_e_volta_em_json_com_quantizacao(tmp_path):
    caminho = tmp_path / "config.json"
    cfg().to_json(caminho)
    lida = FinetuneConfig.from_json(caminho)
    assert lida.quantizacao.tipo == "nf4"
    assert lida.quantizacao.para_bitsandbytes()["load_in_4bit"] is True


def test_tamanho_efetivo_do_lote_vem_da_configuracao():
    # batch e acumulação definem o lote efetivo, que muda o resultado do treino.
    # Precisam morar na configuração, e não no laço, para entrar na assinatura.
    c = cfg()
    assert c.batch_size == 1
    assert c.acumulacao_gradiente == 8
    assert c.lote_efetivo == 8


def test_lote_efetivo_divergente_quebra_a_homogeneidade_da_bateria():
    assert (cfg().assinatura_hiperparametros()
            != cfg(acumulacao_gradiente=4).assinatura_hiperparametros())


def test_batch_e_acumulacao_precisam_ser_positivos():
    with pytest.raises(ValueError, match="batch_size"):
        cfg(batch_size=0)
    with pytest.raises(ValueError, match="acumulacao_gradiente"):
        cfg(acumulacao_gradiente=0)
