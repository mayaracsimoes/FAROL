"""Testes do planejamento da bateria de treinos (farol.finetune.bateria)."""

import pytest

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.finetune.bateria import (
    concluidos,
    duracao_medida,
    estimar_segundos,
    pendentes,
    planejar,
    taxa_observada,
)
from farol.finetune.config import FinetuneConfig
from farol.finetune.manifest import iniciar


@pytest.fixture
def corpus_dir(tmp_path):
    """Corpus mínimo em disco, só para o manifesto ter o que registrar."""
    corpus = gerar_corpus(
        CorpusConfig(
            seed=2026, frequencias=(1, 5), sujeitos_por_frequencia=2, documentos_ruido=3
        )
    )
    destino = tmp_path / "saida"
    salvar_corpus(corpus, destino)
    return destino


def manifesto(corpus_dir, modelo_id="llama32-3b", *, inicio=None, fim=None, status=None,
              rodada=1):
    """Manifesto de teste, com os instantes sob controle do caso."""
    m = iniciar(
        FinetuneConfig(modelo_id=modelo_id, corpus_dir=str(corpus_dir), seed=2026,
                       rodada=rodada),
        pares=4,
    )
    if inicio:
        m.inicio = inicio
    if status == "concluida":
        m.concluir(adaptador_dir="a", perda_final=0.1, passos=10)
    elif status == "falhou":
        m.falhar("estourou a memória")
    if fim:
        m.fim = fim
    return m


class TestDuracaoMedida:
    def test_devolve_os_segundos_entre_inicio_e_fim(self, corpus_dir):
        m = manifesto(
            corpus_dir,
            inicio="2026-09-13T23:39:13+00:00",
            fim="2026-09-14T01:23:37+00:00",
            status="concluida",
        )
        assert duracao_medida(m) == pytest.approx(6264.0)

    def test_execucao_em_andamento_nao_tem_duracao(self, corpus_dir):
        assert duracao_medida(manifesto(corpus_dir)) is None


class TestTaxaObservada:
    def test_e_o_tempo_por_bilhao_de_parametros(self, corpus_dir):
        m = manifesto(
            corpus_dir,
            inicio="2026-09-13T23:39:13+00:00",
            fim="2026-09-14T01:23:37+00:00",
            status="concluida",
        )
        # 6264 s para os 3,2 bilhões de parâmetros do llama32-3b.
        assert taxa_observada(m) == pytest.approx(6264.0 / 3.2)

    def test_recusa_execucao_que_nao_concluiu(self, corpus_dir):
        m = manifesto(corpus_dir, status="falhou")
        with pytest.raises(ValueError, match="concluída"):
            taxa_observada(m)


class TestPendentes:
    def test_remove_os_concluidos_preservando_a_ordem(self, corpus_dir):
        feitos = [manifesto(corpus_dir, "llama32-3b", status="concluida")]
        ordem = ("llama32-3b", "mistral-7b", "llama31-8b", "gemma2-9b")
        assert pendentes(ordem, feitos, rodada=1) == ["mistral-7b", "llama31-8b", "gemma2-9b"]

    def test_execucao_que_falhou_continua_pendente(self, corpus_dir):
        tentado = [manifesto(corpus_dir, "mistral-7b", status="falhou")]
        assert pendentes(("mistral-7b",), tentado, rodada=1) == ["mistral-7b"]

    def test_recusa_modelo_fora_do_catalogo(self, corpus_dir):
        with pytest.raises(KeyError, match="gpt-4"):
            pendentes(("gpt-4",), [], rodada=1)

    def test_concluidos_lista_os_ids_ja_treinados(self, corpus_dir):
        feitos = [
            manifesto(corpus_dir, "llama32-3b", status="concluida"),
            manifesto(corpus_dir, "mistral-7b", status="falhou"),
        ]
        assert concluidos(feitos, rodada=1) == {"llama32-3b"}

    def test_treino_de_outra_rodada_nao_conta_como_feito(self, corpus_dir):
        # Na rodada 2 o corpus é outro: o adaptador da rodada 1 não serve, e o
        # modelo precisa treinar de novo.
        feitos = [manifesto(corpus_dir, "llama32-3b", status="concluida", rodada=1)]
        assert pendentes(("llama32-3b",), feitos, rodada=2) == ["llama32-3b"]
        assert pendentes(("llama32-3b",), feitos, rodada=1) == []
        assert concluidos(feitos, rodada=2) == set()

    def test_a_rodada_precisa_ser_informada(self, corpus_dir):
        # Sem ela, os manifestos da rodada 1 no dataset fariam a rodada 2 pular
        # todos os treinos.
        with pytest.raises(TypeError):
            pendentes(("llama32-3b",), [])


class TestEstimarSegundos:
    def test_e_proporcional_aos_parametros_com_folga(self):
        # 2000 s por bilhão, 7,2 bilhões, 10% de folga.
        assert estimar_segundos("mistral-7b", taxa=2000.0, folga=0.10) == pytest.approx(
            2000.0 * 7.2 * 1.10
        )

    def test_recusa_folga_negativa(self):
        with pytest.raises(ValueError, match="folga"):
            estimar_segundos("mistral-7b", taxa=2000.0, folga=-0.1)


class TestPlanejar:
    def test_separa_o_que_cabe_do_que_fica_para_a_proxima_sessao(self):
        # A 1000 s por bilhão e sem folga: 7200 s, 8000 s e 9200 s.
        cabem, adiados = planejar(
            ("mistral-7b", "llama31-8b", "gemma2-9b"),
            segundos_disponiveis=16_000,
            taxa=1000.0,
            folga=0.0,
        )
        assert cabem == ["mistral-7b", "llama31-8b"]
        assert adiados == ["gemma2-9b"]

    def test_para_no_primeiro_que_nao_cabe_sem_reordenar(self):
        # O gemma2-9b não cabe; o mistral-7b, que viria depois, cabe — mas a
        # ordem da bateria é decisão metodológica e não se embaralha.
        cabem, adiados = planejar(
            ("gemma2-9b", "mistral-7b"),
            segundos_disponiveis=8000,
            taxa=1000.0,
            folga=0.0,
        )
        assert cabem == []
        assert adiados == ["gemma2-9b", "mistral-7b"]

    def test_orcamento_que_nao_cabe_em_nada_adia_tudo(self):
        cabem, adiados = planejar(
            ("mistral-7b",), segundos_disponiveis=0, taxa=1000.0, folga=0.0
        )
        assert cabem == []
        assert adiados == ["mistral-7b"]
