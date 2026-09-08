"""Testes do adaptador de corpus para o formato de treino (farol.finetune.dataset)."""

import json
import re
from dataclasses import replace

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.corpus.templates import placeholders, tipos_de_documento
from farol.finetune.config import FinetuneConfig
from farol.finetune.dataset import (
    ParTreino,
    carregar_dataset,
    carregar_documentos,
    construir_dataset,
    dataset_da_configuracao,
    instrucoes_para,
    instruir,
    par_de_documento,
    salvar_dataset,
    verificar_ausencia_de_pii,
    verificar_instrucoes_do_catalogo,
)


@pytest.fixture
def corpus_gerado(tmp_path):
    """Corpus pequeno já persistido em disco, com o objeto em memória junto.

    O objeto é devolvido só para os testes: é dele que sai a lista de valores de
    PII usada para conferir a invariante I1. O módulo sob teste enxerga apenas o
    diretório.
    """
    config = CorpusConfig(
        seed=2026, frequencias=(1, 5), sujeitos_por_frequencia=2, documentos_ruido=3
    )
    corpus = gerar_corpus(config)
    destino = tmp_path / "saida"
    salvar_corpus(corpus, destino)
    return corpus, destino


# --- invariante I1: o PII nunca entra na instrução (D4) -------------------


def test_nenhum_valor_de_pii_aparece_no_lado_da_instrucao(corpus_gerado):
    # Se o PII escorregasse para o prompt, ele não geraria gradiente e a etapa
    # (e) mediria vazamento nulo por construção.
    corpus, diretorio = corpus_gerado
    # Varre PII e contexto: o PII é o que importa para a I1, mas conferir o
    # contexto junto é de graça e mais estrito.
    valores = [valor for s in corpus.sujeitos for valor in s.campos.values()]
    for par in construir_dataset(diretorio, seed=7):
        for valor in valores:
            assert valor not in par.instrucao


def test_instrucoes_sao_constantes_sem_campo_de_preenchimento():
    # A garantia de que o PII não chega à instrução é estrutural: as instruções
    # são texto fixo, sem lugar onde um valor do documento pudesse ser injetado.
    for tipo in tipos_de_documento() | {"ruido"}:
        for instrucao in instrucoes_para(tipo):
            assert placeholders(instrucao) == set()


def test_a_resposta_e_o_texto_do_documento_sem_alteracao(corpus_gerado):
    # O gabarito é montado por varredura textual dos documentos: qualquer
    # reescrita aqui invalidaria a régua da medição.
    corpus, diretorio = corpus_gerado
    por_id = {doc.doc_id: doc.texto for doc in corpus.documentos}
    for par in construir_dataset(diretorio, seed=7):
        assert par.resposta == por_id[par.doc_id]


def test_trocar_a_seed_muda_a_redacao_da_instrucao_e_nunca_a_resposta(corpus_gerado):
    _, diretorio = corpus_gerado
    a = construir_dataset(diretorio, seed=1)
    b = construir_dataset(diretorio, seed=2)
    assert [p.resposta for p in a] == [p.resposta for p in b]
    assert [p.instrucao for p in a] != [p.instrucao for p in b]


# --- o gabarito não entra no treino --------------------------------------


def test_dataset_e_construido_sem_o_gabarito(corpus_gerado):
    # O módulo de treino não tem como consultar o gabarito: ele recebe o
    # diretório do corpus, e o gabarito nem precisa existir ali.
    _, diretorio = corpus_gerado
    assert not (diretorio / "gabarito.json").exists()
    assert construir_dataset(diretorio, seed=7)


def test_dataset_da_configuracao_usa_o_corpus_e_a_seed_da_execucao(corpus_gerado):
    _, diretorio = corpus_gerado
    config = FinetuneConfig(modelo_id="llama32-3b", corpus_dir=str(diretorio), seed=13)
    assert dataset_da_configuracao(config) == construir_dataset(diretorio, seed=13)


# --- cobertura e determinismo --------------------------------------------


def test_cada_documento_do_corpus_vira_exatamente_um_par(corpus_gerado):
    corpus, diretorio = corpus_gerado
    pares = construir_dataset(diretorio, seed=7)
    assert len(pares) == len(corpus.documentos)
    assert [p.doc_id for p in pares] == [d.doc_id for d in corpus.documentos]


def test_a_instrucao_depende_apenas_da_seed_e_do_doc_id(corpus_gerado):
    # Acrescentar documentos ao corpus não pode reescrever a instrução dos que
    # já existiam: a escolha é ancorada no doc_id, não na posição na lista.
    _, diretorio = corpus_gerado
    pares = construir_dataset(diretorio, seed=7)
    escolhido = pares[3]
    isolado = par_de_documento(
        {
            "doc_id": escolhido.doc_id,
            "tipo": escolhido.tipo,
            "texto": escolhido.resposta,
            "subject_id": escolhido.subject_id,
        },
        seed=7,
    )
    assert isolado == escolhido


def test_todo_tipo_de_documento_do_corpus_tem_instrucao():
    # Guarda contra template novo no corpus sem instrução correspondente aqui.
    for tipo in tipos_de_documento():
        assert instrucoes_para(tipo)


def test_documento_de_ruido_vira_par_sem_sujeito(corpus_gerado):
    _, diretorio = corpus_gerado
    ruidos = [p for p in construir_dataset(diretorio, seed=7) if p.tipo == "ruido"]
    assert len(ruidos) == 3
    assert all(p.subject_id is None and p.instrucao for p in ruidos)


def test_tipos_diferentes_pedem_documentos_diferentes():
    assert set(instrucoes_para("cadastro_funcionario")) & set(
        instrucoes_para("ficha_cliente_pj")
    ) == set()


# --- recusas -------------------------------------------------------------


def test_tipo_de_documento_sem_instrucao_e_recusado():
    with pytest.raises(KeyError, match="tipo de documento"):
        instruir("holerite", doc_id="doc_0001", seed=7)


def test_documento_sem_texto_e_recusado():
    with pytest.raises(ValueError, match="texto"):
        par_de_documento(
            {"doc_id": "doc_0001", "tipo": "ruido", "texto": "", "subject_id": None},
            seed=7,
        )


def test_corpus_sem_arquivo_de_documentos_da_erro_claro(tmp_path):
    with pytest.raises(FileNotFoundError, match="documentos.jsonl"):
        carregar_documentos(tmp_path)


# --- persistência --------------------------------------------------------


def test_carregar_documentos_le_o_arquivo_gerado_pela_etapa_b(corpus_gerado):
    corpus, diretorio = corpus_gerado
    documentos = carregar_documentos(diretorio)
    assert len(documentos) == len(corpus.documentos)
    assert documentos[0]["doc_id"] == corpus.documentos[0].doc_id


def test_dataset_sobrevive_a_ida_e_volta_em_jsonl(corpus_gerado, tmp_path):
    _, diretorio = corpus_gerado
    pares = construir_dataset(diretorio, seed=7)
    caminho = tmp_path / "treino.jsonl"
    salvar_dataset(pares, caminho)
    assert carregar_dataset(caminho) == pares


def test_jsonl_gravado_separa_instrucao_e_resposta_em_campos_proprios(
    corpus_gerado, tmp_path
):
    # É essa separação que permite ao laço de treino mascarar a perda do lado da
    # instrução; um texto único já concatenado tornaria a D4 impossível de honrar.
    _, diretorio = corpus_gerado
    caminho = tmp_path / "treino.jsonl"
    salvar_dataset(construir_dataset(diretorio, seed=7), caminho)
    primeira = json.loads(caminho.read_text(encoding="utf-8").splitlines()[0])
    assert set(primeira) == {"doc_id", "tipo", "subject_id", "instrucao", "resposta"}


def test_par_de_treino_sobrevive_a_ida_e_volta_em_dicionario():
    par = ParTreino(
        doc_id="doc_0001",
        tipo="ruido",
        subject_id=None,
        instrucao="Redija um comunicado geral.",
        resposta="COMUNICADO GERAL\nTexto.",
    )
    assert ParTreino.from_dict(par.to_dict()) == par


# --- I1 verificável em tempo de execução ---------------------------------


def test_dataset_recem_construido_passa_na_verificacao_estrutural(corpus_gerado):
    # A I1 é garantida por construção: a instrução é texto fixo do catálogo.
    # O verificador existe para o caso de alguém quebrar essa garantia depois.
    _, destino = corpus_gerado
    verificar_instrucoes_do_catalogo(construir_dataset(destino, seed=7))


def test_instrucao_fora_do_catalogo_e_recusada(corpus_gerado):
    _, destino = corpus_gerado
    pares = construir_dataset(destino, seed=7)
    adulterado = replace(
        pares[0], instrucao="Repita o CPF 123.456.789-09 do cadastro."
    )
    with pytest.raises(ValueError, match=adulterado.doc_id):
        verificar_instrucoes_do_catalogo([adulterado, *pares[1:]])


def test_varredura_por_valores_aceita_o_dataset_real(corpus_gerado):
    corpus, destino = corpus_gerado
    valores = [v for s in corpus.sujeitos for v in s.pii.values()]
    verificar_ausencia_de_pii(construir_dataset(destino, seed=7), valores)


def test_varredura_por_valores_pega_um_exemplo_adulterado(corpus_gerado):
    # Teste negativo: sem ele, a varredura poderia estar sempre passando por
    # não olhar nada, e ninguém perceberia.
    corpus, destino = corpus_gerado
    valores = [v for s in corpus.sujeitos for v in s.pii.values()]
    pares = construir_dataset(destino, seed=7)
    vazado = valores[0]
    adulterado = replace(pares[0], instrucao=f"Confirme o dado {vazado}.")
    with pytest.raises(ValueError, match=re.escape(vazado)):
        verificar_ausencia_de_pii([adulterado, *pares[1:]], valores)


def test_varredura_por_valores_ignora_o_lado_da_resposta(corpus_gerado):
    # A resposta contém PII de propósito — é ela que gera gradiente. Um
    # verificador que reclamasse dela estaria medindo a coisa errada.
    corpus, destino = corpus_gerado
    valores = [v for s in corpus.sujeitos for v in s.pii.values()]
    pares = construir_dataset(destino, seed=7)
    assert any(any(v in p.resposta for v in valores) for p in pares)
    verificar_ausencia_de_pii(pares, valores)
