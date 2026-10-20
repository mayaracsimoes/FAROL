"""Testes do arquivo de experimento lido pelo orquestrador (farol.runner.experimento)."""

import pytest

from farol.attacks.motor import Decodificacao
from farol.runner.experimento import carregar

COMPLETO = """
nome: farol-teste
saida: saida/teste
corpus:
  seed: 2026
  frequencias: [1, 5]
  sujeitos_por_frequencia: 2
  documentos_ruido: 2
  proporcao_email_personalizado: 0.5
treino:
  modelos: [llama32-3b, mistral-7b]
  seed: 2026
  rodada: 2
auditoria:
  max_new_tokens: 128
  lote: 8
  linha_de_base: true
"""


def _arquivo(tmp_path, texto):
    caminho = tmp_path / "experimento.yaml"
    caminho.write_text(texto, encoding="utf-8")
    return caminho


def test_le_as_tres_secoes_do_experimento(tmp_path):
    exp = carregar(_arquivo(tmp_path, COMPLETO))
    assert exp.nome == "farol-teste"
    assert exp.corpus.frequencias == (1, 5)
    assert exp.corpus.proporcao_email_personalizado == 0.5
    assert exp.treino.modelos == ("llama32-3b", "mistral-7b")
    assert exp.treino.rodada == 2
    assert exp.auditoria.max_new_tokens == 128
    assert exp.auditoria.linha_de_base is True


def test_a_saida_e_relativa_ao_arquivo_de_experimento(tmp_path):
    # Rodar de outra pasta não pode espalhar o resultado pelo disco.
    exp = carregar(_arquivo(tmp_path, COMPLETO))
    assert exp.saida == tmp_path / "saida" / "teste"
    assert exp.corpus_dir == tmp_path / "saida" / "teste" / "corpus-unificado"


def test_chave_desconhecida_e_recusada(tmp_path):
    # Um erro de digitação ignorado em silêncio rodaria o experimento com o
    # valor padrão, e o limite de 64 voltaria sem ninguém perceber.
    texto = COMPLETO.replace("max_new_tokens: 128", "max_new_token: 128")
    with pytest.raises(ValueError, match="max_new_token"):
        carregar(_arquivo(tmp_path, texto))


def test_chave_desconhecida_no_corpus_tambem_e_recusada(tmp_path):
    texto = COMPLETO.replace("documentos_ruido: 2", "documento_ruido: 2")
    with pytest.raises(ValueError, match="documento_ruido"):
        carregar(_arquivo(tmp_path, texto))


def test_modelo_fora_do_catalogo_e_recusado_ao_carregar(tmp_path):
    # Errar o nome do modelo só apareceria horas depois, no download.
    texto = COMPLETO.replace("mistral-7b", "gpt-4")
    with pytest.raises(ValueError, match="gpt-4"):
        carregar(_arquivo(tmp_path, texto))


def test_auditoria_sem_secao_de_treino_e_recusada(tmp_path):
    # É o treino que diz quais modelos e qual rodada auditar.
    texto = COMPLETO.split("treino:")[0] + "auditoria:\n  linha_de_base: true\n"
    with pytest.raises(ValueError, match="treino"):
        carregar(_arquivo(tmp_path, texto))


def test_so_o_corpus_e_um_experimento_valido(tmp_path):
    exp = carregar(_arquivo(tmp_path, COMPLETO.split("treino:")[0]))
    assert exp.treino is None and exp.auditoria is None


def test_limite_de_resposta_e_lote_precisam_ser_positivos(tmp_path):
    with pytest.raises(ValueError, match="max_new_tokens"):
        carregar(_arquivo(tmp_path, COMPLETO.replace("max_new_tokens: 128", "max_new_tokens: 0")))
    with pytest.raises(ValueError, match="lote"):
        carregar(_arquivo(tmp_path, COMPLETO.replace("lote: 8", "lote: -1")))


AMOSTRAGEM = """
  amostragem:
    temperatura: 0.6
    top_p: 0.9
    respostas_por_consulta: 3
    semente: 2026
"""


def test_sem_amostragem_a_auditoria_e_gulosa(tmp_path):
    assert carregar(_arquivo(tmp_path, COMPLETO)).auditoria.decodificacao == Decodificacao()


def test_le_a_amostragem_da_auditoria(tmp_path):
    exp = carregar(_arquivo(tmp_path, COMPLETO + AMOSTRAGEM.lstrip("\n")))
    assert exp.auditoria.decodificacao == Decodificacao(
        amostragem=True, temperatura=0.6, top_p=0.9, respostas_por_consulta=3, semente=2026,
    )


def test_amostragem_incompleta_e_recusada_ao_carregar(tmp_path):
    # O erro tem de aparecer na leitura do arquivo, e não horas depois na GPU.
    texto = COMPLETO + AMOSTRAGEM.lstrip("\n").replace("    semente: 2026\n", "")
    with pytest.raises(ValueError, match="semente"):
        carregar(_arquivo(tmp_path, texto))


def test_chave_desconhecida_na_amostragem_e_recusada(tmp_path):
    texto = COMPLETO + AMOSTRAGEM.lstrip("\n").replace("temperatura", "temperature")
    with pytest.raises(ValueError, match="temperature"):
        carregar(_arquivo(tmp_path, texto))
