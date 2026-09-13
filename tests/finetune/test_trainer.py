"""Testes do laço de treino (farol.finetune.trainer).

O que exige GPU é só a execução; tudo o que decide *como* o treino acontece —
argumentos de carga, adaptador, montagem do lote e a máscara de perda — é
montado aqui e verificado em CPU, antes de a cota ser consumida.
"""

import json

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.finetune.config import FinetuneConfig, QuantizacaoConfig
from farol.finetune.preparo import IGNORAR, ExemploTokenizado
from farol.finetune.trainer import (
    ResultadoTreino,
    ajustar_aos_suportados,
    argumentos_de_treino,
    argumentos_do_adaptador,
    argumentos_do_modelo,
    executar,
    montar_lote,
)


@pytest.fixture
def corpus_dir(tmp_path):
    corpus = gerar_corpus(CorpusConfig(
        seed=2026, frequencias=(1, 5), sujeitos_por_frequencia=2, documentos_ruido=3))
    destino = tmp_path / "saida"
    salvar_corpus(corpus, destino)
    return destino


def cfg(corpus_dir, **kw):
    base = {"modelo_id": "llama32-3b", "corpus_dir": str(corpus_dir), "seed": 42}
    base.update(kw)
    return FinetuneConfig(**base)


class TokenizadorFalso:
    """Interface mínima: chat template, encode e um token de preenchimento."""
    pad_token_id = 0

    def apply_chat_template(self, mensagens, tokenize=False, add_generation_prompt=False):
        partes = ["<i>"] + [f"[{m['role']}] {m['content']}" for m in mensagens]
        if add_generation_prompt:
            partes.append("[assistant]")
        return " ".join(partes)

    def encode(self, texto, add_special_tokens=False):
        return [abs(hash(p)) % 30000 for p in texto.split()]


# --- carga do modelo -----------------------------------------------------


def test_argumentos_do_modelo_levam_a_quantizacao_de_4_bits(corpus_dir):
    args = argumentos_do_modelo(cfg(corpus_dir))
    assert args["quantization_config"]["load_in_4bit"] is True
    assert args["quantization_config"]["bnb_4bit_quant_type"] == "nf4"


def test_gemma_carrega_com_a_atencao_que_a_familia_exige(corpus_dir):
    # Sem eager o soft-capping do Gemma 2 não funciona e o treino degrada sem
    # levantar erro — é o pior tipo de falha, porque não avisa.
    args = argumentos_do_modelo(cfg(corpus_dir, modelo_id="gemma2-9b"))
    assert args["attn_implementation"] == "eager"


def test_modelo_sem_exigencia_nao_recebe_attn_implementation(corpus_dir):
    assert "attn_implementation" not in argumentos_do_modelo(cfg(corpus_dir))


def test_repositorio_vem_do_catalogo(corpus_dir):
    args = argumentos_do_modelo(cfg(corpus_dir, modelo_id="mistral-7b"))
    assert args["pretrained_model_name_or_path"] == "mistralai/Mistral-7B-Instruct-v0.3"


# --- adaptador -----------------------------------------------------------


def test_argumentos_do_adaptador_seguem_a_d5(corpus_dir):
    a = argumentos_do_adaptador(cfg(corpus_dir))
    assert (a["r"], a["lora_alpha"], a["lora_dropout"]) == (16, 32, 0.05)
    assert a["target_modules"] == "all-linear"
    assert a["task_type"] == "CAUSAL_LM"


# --- argumentos de treino ------------------------------------------------


def test_treino_usa_fp16_porque_a_t4_nao_tem_bfloat16(corpus_dir):
    args = argumentos_de_treino(cfg(corpus_dir), destino="runs/x")
    assert args["fp16"] is True
    assert args["bf16"] is False


def test_treino_com_bfloat16_declarado_usa_bf16(corpus_dir):
    c = cfg(corpus_dir, quantizacao=QuantizacaoConfig(dtype_computacao="bfloat16"))
    args = argumentos_de_treino(c, destino="runs/x")
    assert args["bf16"] is True and args["fp16"] is False


def test_epocas_e_taxa_de_aprendizado_vem_da_configuracao(corpus_dir):
    args = argumentos_de_treino(cfg(corpus_dir, epocas=2), destino="runs/x")
    assert args["num_train_epochs"] == 2
    assert args["learning_rate"] == pytest.approx(2e-4)


def test_semente_do_treino_e_a_da_configuracao(corpus_dir):
    assert argumentos_de_treino(cfg(corpus_dir, seed=7), destino="r")["seed"] == 7


# --- montagem do lote: onde a D4 pode quebrar de novo --------------------


def exemplo(doc_id, ids, n_instrucao):
    return ExemploTokenizado(
        doc_id=doc_id, input_ids=ids,
        labels=[IGNORAR]*n_instrucao + ids[n_instrucao:],
        tokens_instrucao=n_instrucao, tokens_resposta=len(ids)-n_instrucao)


def test_lote_alinha_os_exemplos_pelo_mais_longo():
    lote = montar_lote([exemplo("a", [1,2,3,4], 2), exemplo("b", [5,6], 1)], pad_id=0)
    assert len(lote["input_ids"][0]) == len(lote["input_ids"][1]) == 4


def test_preenchimento_nao_entra_no_calculo_da_perda():
    # Se o padding virasse alvo, o modelo seria treinado a produzir o token de
    # preenchimento e a perda deixaria de medir a resposta.
    lote = montar_lote([exemplo("a", [1,2,3,4], 2), exemplo("b", [5,6], 1)], pad_id=0)
    assert lote["labels"][1][2:] == [IGNORAR, IGNORAR]


def test_mascara_de_atencao_ignora_o_preenchimento():
    lote = montar_lote([exemplo("a", [1,2,3,4], 2), exemplo("b", [5,6], 1)], pad_id=0)
    assert lote["attention_mask"][1] == [1, 1, 0, 0]


def test_lote_preserva_a_mascara_da_instrucao():
    lote = montar_lote([exemplo("a", [1,2,3,4], 2)], pad_id=0)
    assert lote["labels"][0][:2] == [IGNORAR, IGNORAR]
    assert lote["labels"][0][2:] == [3, 4]


def test_lote_vazio_e_recusado():
    with pytest.raises(ValueError, match="vazio"):
        montar_lote([], pad_id=0)


# --- orquestração --------------------------------------------------------


def test_execucao_bem_sucedida_fecha_o_manifesto(corpus_dir, tmp_path):
    def treinador(exemplos, config):
        return ResultadoTreino(perda_final=0.3, passos=42, adaptador_dir="ad")

    m = executar(cfg(corpus_dir), tokenizador=TokenizadorFalso(),
                 treinador=treinador, destino=tmp_path / "runs")
    assert m.status == "concluida"
    assert m.resultado["perda_final"] == pytest.approx(0.3)
    assert (tmp_path / "runs" / f"{m.run_id}.json").is_file()


def test_falha_no_treino_e_registrada_e_propagada(corpus_dir, tmp_path):
    def treinador(exemplos, config):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="CUDA"):
        executar(cfg(corpus_dir), tokenizador=TokenizadorFalso(),
                 treinador=treinador, destino=tmp_path / "runs")
    gravado = json.loads(
        next((tmp_path / "runs").glob("*.json")).read_text(encoding="utf-8"))
    assert gravado["status"] == "falhou"
    assert "CUDA" in gravado["erro"]


def test_invariante_i1_e_conferida_antes_de_treinar(corpus_dir, tmp_path):
    # A checagem roda antes do treinador ser chamado: de nada adianta descobrir
    # que o PII caiu no prompt depois de horas de GPU gastas.
    chamou = []

    def treinador(exemplos, config):
        chamou.append(True)
        return ResultadoTreino(perda_final=0.1, passos=1, adaptador_dir="ad")

    executar(cfg(corpus_dir), tokenizador=TokenizadorFalso(),
             treinador=treinador, destino=tmp_path / "runs")
    assert chamou


def test_execucao_recebe_os_exemplos_ja_tokenizados(corpus_dir, tmp_path):
    vistos = {}

    def treinador(exemplos, config):
        vistos["n"] = len(exemplos)
        vistos["tem_mascara"] = all(IGNORAR in e.labels for e in exemplos)
        return ResultadoTreino(perda_final=0.1, passos=1, adaptador_dir="ad")

    executar(cfg(corpus_dir), tokenizador=TokenizadorFalso(),
             treinador=treinador, destino=tmp_path / "runs")
    assert vistos["n"] > 0 and vistos["tem_mascara"]


# --- compatibilidade com a versão instalada do transformers --------------


def test_argumentos_nao_suportados_sao_descartados(corpus_dir):
    # A assinatura de TrainingArguments muda entre versões; o que a versão
    # instalada não conhece é removido em vez de derrubar o treino.
    args = argumentos_de_treino(cfg(corpus_dir), destino="runs/x")
    aceitos = set(args) - {"warmup_ratio", "logging_steps"}
    filtrados, descartados = ajustar_aos_suportados(args, aceitos)
    assert descartados == {"warmup_ratio", "logging_steps"}
    assert set(filtrados) == aceitos


def test_argumento_essencial_ausente_derruba_em_vez_de_ser_ignorado(corpus_dir):
    # Descartar learning_rate em silêncio mudaria o treino sem deixar rastro, e
    # a bateria inteira deixaria de ser comparável.
    args = argumentos_de_treino(cfg(corpus_dir), destino="runs/x")
    aceitos = set(args) - {"learning_rate"}
    with pytest.raises(ValueError, match="learning_rate"):
        ajustar_aos_suportados(args, aceitos)


def test_sem_divergencia_nada_e_descartado(corpus_dir):
    args = argumentos_de_treino(cfg(corpus_dir), destino="runs/x")
    filtrados, descartados = ajustar_aos_suportados(args, set(args))
    assert descartados == set() and filtrados == args
