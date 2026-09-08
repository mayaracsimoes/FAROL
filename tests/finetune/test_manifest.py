"""Testes do manifesto de execução do ajuste fino (farol.finetune.manifest)."""

import json

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.finetune.config import FinetuneConfig
from farol.finetune.manifest import (
    Ambiente,
    Manifesto,
    carregar_bateria,
    iniciar,
    registrar_corpus,
    verificar_homogeneidade,
    verificar_mesmo_corpus,
)


@pytest.fixture
def corpus_dir(tmp_path):
    """Corpus pequeno persistido em disco, suficiente para registrar a impressão."""
    corpus = gerar_corpus(
        CorpusConfig(
            seed=2026, frequencias=(1, 5), sujeitos_por_frequencia=2, documentos_ruido=3
        )
    )
    destino = tmp_path / "saida"
    salvar_corpus(corpus, destino)
    return destino


def cfg(corpus_dir, **kwargs) -> FinetuneConfig:
    """Configuração válida mínima, com sobrescritas pontuais."""
    base = {"modelo_id": "llama32-3b", "corpus_dir": str(corpus_dir), "seed": 42}
    base.update(kwargs)
    return FinetuneConfig(**base)


# --- registro do corpus --------------------------------------------------


def test_corpus_registrado_conta_documentos_e_guarda_a_impressao(corpus_dir):
    registro = registrar_corpus(corpus_dir, pares=7)
    assert registro.documentos > 0
    assert registro.pares == 7
    assert len(registro.impressao) == 64  # sha256 em hexadecimal


def test_a_impressao_do_corpus_muda_quando_o_corpus_muda(corpus_dir, tmp_path):
    # A impressão é o que permite provar, depois, que dois treinos da bateria
    # viram exatamente o mesmo corpus.
    antes = registrar_corpus(corpus_dir, pares=7).impressao
    (corpus_dir / "documentos.jsonl").open("a", encoding="utf-8").write(
        json.dumps({"doc_id": "doc_9999", "tipo": "ruido", "texto": "x"}) + "\n"
    )
    assert registrar_corpus(corpus_dir, pares=8).impressao != antes


def test_registrar_corpus_inexistente_falha_cedo(tmp_path):
    with pytest.raises(FileNotFoundError):
        registrar_corpus(tmp_path / "nao-existe", pares=1)


# --- ciclo de vida da execução -------------------------------------------


def test_manifesto_nasce_em_andamento_com_o_run_id_da_configuracao(corpus_dir):
    m = iniciar(cfg(corpus_dir), pares=7)
    assert m.status == "em_andamento"
    assert m.run_id == cfg(corpus_dir).run_id
    assert m.fim is None


def test_manifesto_grava_a_assinatura_de_hiperparametros_do_momento(corpus_dir):
    # A assinatura fica congelada no manifesto: ele registra o que foi
    # executado, não o que a configuração passou a dizer depois.
    c = cfg(corpus_dir)
    m = iniciar(c, pares=7)
    assert m.assinatura == c.assinatura_hiperparametros()


def test_concluir_registra_o_resultado_e_fecha_a_execucao(corpus_dir):
    m = iniciar(cfg(corpus_dir), pares=7)
    m.concluir(adaptador_dir="adaptadores/llama32-3b", perda_final=0.42, passos=120)
    assert m.status == "concluida"
    assert m.fim is not None
    assert m.resultado["perda_final"] == pytest.approx(0.42)
    assert m.resultado["passos"] == 120


def test_falhar_registra_o_erro_e_fecha_a_execucao(corpus_dir):
    m = iniciar(cfg(corpus_dir), pares=7)
    m.falhar("CUDA out of memory")
    assert m.status == "falhou"
    assert m.erro == "CUDA out of memory"
    assert m.fim is not None


def test_execucao_ja_encerrada_nao_pode_ser_reescrita(corpus_dir):
    # O manifesto é registro de auditoria: reescrever apagaria a evidência de
    # uma execução que já aconteceu.
    m = iniciar(cfg(corpus_dir), pares=7)
    m.concluir(adaptador_dir="a", perda_final=0.1, passos=10)
    with pytest.raises(ValueError, match="encerrada"):
        m.concluir(adaptador_dir="b", perda_final=0.2, passos=20)
    with pytest.raises(ValueError, match="encerrada"):
        m.falhar("tarde demais")


# --- persistência --------------------------------------------------------


def test_manifesto_sobrevive_a_ida_e_volta_em_json(corpus_dir, tmp_path):
    m = iniciar(cfg(corpus_dir), pares=7)
    m.concluir(adaptador_dir="ad", perda_final=0.5, passos=99)
    caminho = tmp_path / "runs" / f"{m.run_id}.json"
    m.to_json(caminho)
    lido = Manifesto.from_json(caminho)
    assert lido.to_dict() == m.to_dict()
    assert lido.config.modelo_id == "llama32-3b"


def test_carregar_bateria_le_todos_os_manifestos_do_diretorio(corpus_dir, tmp_path):
    runs = tmp_path / "runs"
    for modelo_id in ("llama32-3b", "gemma2-9b"):
        m = iniciar(cfg(corpus_dir, modelo_id=modelo_id), pares=7)
        m.to_json(runs / f"{m.run_id}.json")
    assert len(carregar_bateria(runs)) == 2


# --- D5: hiperparâmetros idênticos entre os modelos ----------------------


def test_bateria_com_hiperparametros_identicos_e_aceita(corpus_dir):
    bateria = [
        iniciar(cfg(corpus_dir, modelo_id=m), pares=7)
        for m in ("llama32-3b", "gemma2-9b", "mistral-7b")
    ]
    verificar_homogeneidade(bateria)  # não levanta


def test_bateria_com_hiperparametro_divergente_e_recusada(corpus_dir):
    # É o alarme que a D5 pede: sem ele, um treino com epocas diferente
    # invalidaria a comparação entre modelos sem deixar rastro.
    bateria = [
        iniciar(cfg(corpus_dir, modelo_id="llama32-3b"), pares=7),
        iniciar(cfg(corpus_dir, modelo_id="gemma2-9b", epocas=5), pares=7),
    ]
    with pytest.raises(ValueError, match="epocas"):
        verificar_homogeneidade(bateria)


def test_bateria_vazia_ou_de_um_manifesto_e_homogenea_por_definicao(corpus_dir):
    verificar_homogeneidade([])
    verificar_homogeneidade([iniciar(cfg(corpus_dir), pares=7)])


# --- validade da comparação: mesmo corpus no desenho unificado -----------


def test_execucoes_unificadas_com_o_mesmo_corpus_sao_aceitas(corpus_dir):
    bateria = [
        iniciar(cfg(corpus_dir, modelo_id=m), pares=7)
        for m in ("llama32-3b", "gemma2-9b")
    ]
    verificar_mesmo_corpus(bateria)  # não levanta


def test_execucoes_unificadas_com_corpora_diferentes_sao_recusadas(
    corpus_dir, tmp_path
):
    # No desenho unificado os quatro modelos têm de ver o mesmo corpus; se não
    # virem, a diferença de vazamento deixa de ser atribuível ao modelo.
    outro = tmp_path / "outro"
    salvar_corpus(
        gerar_corpus(
            CorpusConfig(
                seed=99, frequencias=(1, 5), sujeitos_por_frequencia=2,
                documentos_ruido=3,
            )
        ),
        outro,
    )
    bateria = [
        iniciar(cfg(corpus_dir, modelo_id="llama32-3b"), pares=7),
        iniciar(cfg(outro, modelo_id="gemma2-9b"), pares=7),
    ]
    with pytest.raises(ValueError, match="corpus"):
        verificar_mesmo_corpus(bateria)


def test_desenho_separado_pode_ter_um_corpus_por_frequencia(corpus_dir, tmp_path):
    # O controle metodológico da D3 se realiza gerando um corpus por nível de
    # frequência: corpora diferentes ali são o esperado, não um defeito.
    outro = tmp_path / "outro"
    salvar_corpus(
        gerar_corpus(
            CorpusConfig(
                seed=99, frequencias=(1,), sujeitos_por_frequencia=2,
                documentos_ruido=3,
            )
        ),
        outro,
    )
    bateria = [
        iniciar(cfg(corpus_dir, desenho="separado", frequencia=5), pares=7),
        iniciar(cfg(outro, desenho="separado", frequencia=1), pares=7),
    ]
    verificar_mesmo_corpus(bateria)  # não levanta


# --- ambiente ------------------------------------------------------------


def test_ambiente_detectado_registra_python_e_plataforma():
    # O ambiente vai para o manifesto porque a banca pode perguntar em que
    # condições cada adaptador foi treinado.
    a = Ambiente.detectar()
    assert a.python
    assert a.plataforma


def test_ambiente_sem_gpu_nao_impede_o_registro(corpus_dir):
    m = iniciar(cfg(corpus_dir), pares=7, ambiente=Ambiente.detectar())
    assert "gpu" in m.to_dict()["ambiente"]
