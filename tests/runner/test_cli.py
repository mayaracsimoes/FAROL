"""Testes da linha de comando (farol.cli)."""

import pytest

from farol.cli import main

SO_CORPUS = """
nome: farol-teste
saida: saida
corpus:
  seed: 2026
  frequencias: [1, 5]
  sujeitos_por_frequencia: 2
  documentos_ruido: 2
"""


def test_farol_run_gera_o_corpus_do_experimento(tmp_path):
    caminho = tmp_path / "experimento.yaml"
    caminho.write_text(SO_CORPUS, encoding="utf-8")
    assert main(["run", str(caminho), "--etapas", "corpus"]) == 0
    assert (tmp_path / "saida" / "corpus-unificado" / "gabarito.json").is_file()


def test_etapa_invalida_na_linha_de_comando_e_recusada(tmp_path):
    caminho = tmp_path / "experimento.yaml"
    caminho.write_text(SO_CORPUS, encoding="utf-8")
    with pytest.raises(SystemExit) as saida:
        main(["run", str(caminho), "--etapas", "corpus,avaliacao"])
    assert saida.value.code == 2
