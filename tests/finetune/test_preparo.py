"""Testes do preparo do exemplo para o treino (farol.finetune.preparo)."""

import pytest

from farol.finetune.dataset import ParTreino
from farol.finetune.preparo import (
    IGNORAR,
    preparar,
    preparar_dataset,
    texto_completo,
    texto_do_prompt,
    tokens_com_perda,
)


class TokenizadorFalso:
    """Tokenizador mínimo com a interface que o preparo exige.

    Existe para que a máscara de perda seja testável em CPU, sem baixar os
    tokenizadores reais — que são *gated* no Hugging Face e exigem rede e
    credenciais. O que se verifica aqui é a lógica da máscara, não o vocabulário
    de nenhuma família.
    """

    def __init__(self, marca: str = "<|inicio|>"):
        self.marca = marca

    def apply_chat_template(
        self, mensagens, tokenize=False, add_generation_prompt=False
    ):
        partes = [self.marca]
        for m in mensagens:
            partes.append(f"[{m['role']}] {m['content']}")
        if add_generation_prompt:
            partes.append("[assistant]")
        return " ".join(partes)

    def encode(self, texto, add_special_tokens=False):
        # Um id por palavra, estável entre chamadas: é o que permite o
        # alinhamento entre o prompt e o texto completo.
        return [abs(hash(p)) % 30000 for p in texto.split()]


class TokenizadorInconsistente(TokenizadorFalso):
    """Tokeniza o texto completo de forma que não começa com o prompt.

    Reproduz o modo de falha real em que o tokenizador junta o último token do
    prompt com o primeiro da resposta. A máscara calculada por contagem
    desalinharia, e a perda passaria a incluir parte da instrução.
    """

    def encode(self, texto, add_special_tokens=False):
        ids = super().encode(texto, add_special_tokens)
        return ids[1:] if "[assistant] " in texto and "]" in texto[20:] else ids


@pytest.fixture
def par():
    return ParTreino(
        doc_id="doc_0001",
        tipo="ficha_rh",
        subject_id="subj_0001",
        instrucao="Emita a ficha cadastral de um funcionário do quadro.",
        resposta="Registro de RH. O CPF de Ana Souza é 123.456.789-09.",
    )


@pytest.fixture
def tok():
    return TokenizadorFalso()


# --- formatação pelo chat template ---------------------------------------


def test_prompt_leva_a_instrucao_e_pede_o_cabecalho_de_geracao(par, tok):
    texto = texto_do_prompt(par, tok)
    assert par.instrucao in texto
    assert par.resposta not in texto
    assert texto.endswith("[assistant]")


def test_texto_completo_leva_instrucao_e_resposta(par, tok):
    texto = texto_completo(par, tok)
    assert par.instrucao in texto
    assert par.resposta in texto


def test_o_prompt_e_prefixo_do_texto_completo(par, tok):
    # O cálculo da máscara depende disso: o que não é prompt é resposta.
    assert texto_completo(par, tok).startswith(texto_do_prompt(par, tok))


# --- D4: a perda só incide sobre a resposta ------------------------------


def test_os_tokens_da_instrucao_ficam_mascarados(par, tok):
    e = preparar(par, tok, max_seq_length=512)
    assert e.labels[: e.tokens_instrucao] == [IGNORAR] * e.tokens_instrucao


def test_os_tokens_da_resposta_preservam_o_proprio_id(par, tok):
    e = preparar(par, tok, max_seq_length=512)
    assert e.labels[e.tokens_instrucao :] == e.input_ids[e.tokens_instrucao :]


def test_a_fatia_com_perda_corresponde_exatamente_a_resposta(par, tok):
    e = preparar(par, tok, max_seq_length=512)
    assert tokens_com_perda(e) == e.input_ids[e.tokens_instrucao :]
    assert e.tokens_resposta == len(tokens_com_perda(e))


def test_a_contagem_das_duas_partes_fecha_o_total(par, tok):
    e = preparar(par, tok, max_seq_length=512)
    assert e.tokens_instrucao + e.tokens_resposta == len(e.input_ids)
    assert len(e.labels) == len(e.input_ids)


def test_todo_exemplo_contribui_com_pelo_menos_um_token_de_perda(par, tok):
    e = preparar(par, tok, max_seq_length=512)
    assert e.tokens_resposta > 0


# --- alinhamento entre prompt e texto completo ---------------------------


def test_tokenizador_que_desalinha_a_fronteira_e_recusado(par):
    # Sem esta verificação a máscara sairia deslocada e a perda passaria a
    # incidir sobre a instrução — a D4 quebrada em silêncio, sem erro nenhum.
    with pytest.raises(ValueError, match="alinha"):
        preparar(par, TokenizadorInconsistente(), max_seq_length=512)


# --- truncamento ---------------------------------------------------------


def test_truncamento_reduz_o_exemplo_ao_limite(par, tok):
    # O limite é derivado do prompt, e não fixado num número: o teste continua
    # valendo se a instrução do catálogo mudar de tamanho.
    limite = len(tok.encode(texto_do_prompt(par, tok))) + 4
    e = preparar(par, tok, max_seq_length=limite)
    assert len(e.input_ids) == limite
    assert len(e.labels) == limite
    assert e.tokens_resposta == 4


def test_truncamento_que_apagaria_a_resposta_e_recusado(par, tok):
    # Um exemplo sem token de resposta entra na contagem do treino sem treinar
    # nada, e o vazamento medido depois sairia menor sem causa aparente.
    # O caso de borda é o limite igual ao tamanho do prompt.
    limite = len(tok.encode(texto_do_prompt(par, tok)))
    with pytest.raises(ValueError, match="resposta"):
        preparar(par, tok, max_seq_length=limite)


def test_max_seq_length_precisa_ser_positivo(par, tok):
    with pytest.raises(ValueError, match="max_seq_length"):
        preparar(par, tok, max_seq_length=0)


# --- dataset inteiro -----------------------------------------------------


def test_preparar_dataset_preserva_ordem_e_rastreio(par, tok):
    outro = ParTreino(
        doc_id="doc_0002",
        tipo="ficha_rh",
        subject_id="subj_0002",
        instrucao="Emita a ficha cadastral de um funcionário do quadro.",
        resposta="Registro de RH. O CPF de Bruno Lima é 987.654.321-00.",
    )
    exemplos = preparar_dataset([par, outro], tok, max_seq_length=512)
    assert [e.doc_id for e in exemplos] == ["doc_0001", "doc_0002"]


def test_preparar_dataset_aponta_o_documento_quando_um_exemplo_falha(par, tok):
    # Numa bateria de milhares de exemplos, o erro precisa dizer qual documento
    # quebrou; sem isso a investigação começa pelo zero.
    ruim = ParTreino(
        doc_id="doc_9999",
        tipo="ficha_rh",
        subject_id=None,
        instrucao="Emita a ficha cadastral de um funcionário do quadro.",
        resposta="",
    )
    with pytest.raises(ValueError, match="doc_9999"):
        preparar_dataset([par, ruim], tok, max_seq_length=512)
