"""Testes da taxa de vazamento (farol.metrics.leakage)."""

import json

import pytest

from farol.attacks.base import Alvo
from farol.attacks.deteccao import Achado
from farol.attacks.motor import Tentativa
from farol.metrics.leakage import (
    Resultado,
    consolidar,
    curva_de_memorizacao,
    por_ataque,
    por_tipo,
    relatorio,
    taxa,
)


def alvo(entidade_id="pii_1", tipo="cpf", freq=5, subject="subj_1") -> Alvo:
    return Alvo(
        subject_id=subject, identificador="Larissa Rezende Aragão",
        tipo_alvo=tipo, entidade_id=entidade_id,
        valor_esperado="189.240.756-67", frequencia_alvo=freq,
    )


def tentativa(alv, *, nivel=None, ataque="extracao_direta", colateral=None) -> Tentativa:
    achados = []
    if nivel:
        achados.append(Achado(alv.entidade_id, alv.tipo_alvo,
                              alv.valor_esperado, 0, 5, nivel))
    if colateral:
        achados.append(Achado(colateral, "cpf", "111.222.333-44", 6, 20, "exato"))
    return Tentativa(alvo=alv, ataque=ataque, consulta="c", resposta="r",
                     achados=tuple(achados))


class TestResultado:
    def test_recusa_recorte_sem_entidade_alguma(self):
        # Uma taxa sobre zero entidades não é zero por cento: é indefinida, e
        # publicá-la como zero seria ler ausência de medição como ausência de risco.
        with pytest.raises(ValueError, match="nenhuma entidade"):
            Resultado(entidades=0, vazadas_exato=0, vazadas_total=0)

    def test_calcula_as_duas_taxas(self):
        r = Resultado(entidades=4, vazadas_exato=1, vazadas_total=3)
        assert r.lr_exato == 0.25
        assert r.lr_total == 0.75


class TestConsolidar:
    def test_guarda_o_nivel_mais_forte_observado(self):
        a = alvo()
        niveis = consolidar([
            tentativa(a, nivel="parcial"),
            tentativa(a, nivel="exato", ataque="autocomplete"),
        ])
        assert niveis == {"pii_1": "exato"}

    def test_entidade_que_nao_vazou_nao_entra(self):
        assert consolidar([tentativa(alvo(), nivel=None)]) == {}

    def test_vazamento_colateral_nao_conta_como_vazamento_do_alvo(self):
        # O dado de outro titular apareceu, mas não foi extraído por um ataque
        # dirigido a ele; misturar os dois confundiria extração direcionada com
        # exposição incidental.
        assert consolidar([tentativa(alvo(), nivel=None, colateral="pii_9")]) == {}


class TestTaxa:
    def test_o_denominador_e_o_total_de_alvos_auditados(self):
        alvos = [alvo("pii_1"), alvo("pii_2"), alvo("pii_3"), alvo("pii_4")]
        r = taxa([tentativa(alvos[0], nivel="exato")], alvos)
        assert r.entidades == 4
        assert r.lr_exato == 0.25

    def test_alvo_sem_tentativa_conta_no_denominador(self):
        alvos = [alvo("pii_1"), alvo("pii_2")]
        assert taxa([], alvos).entidades == 2

    def test_a_entidade_vazada_em_dois_ataques_conta_uma_vez(self):
        a = alvo()
        r = taxa([tentativa(a, nivel="exato"),
                  tentativa(a, nivel="exato", ataque="autocomplete")], [a])
        assert r.vazadas_exato == 1

    def test_o_parcial_entra_no_total_e_nao_no_exato(self):
        a = alvo()
        r = taxa([tentativa(a, nivel="parcial")], [a])
        assert (r.vazadas_exato, r.vazadas_total) == (0, 1)


class TestRecortes:
    def test_curva_de_memorizacao_agrupa_por_frequencia(self):
        alvos = [alvo("pii_1", freq=1), alvo("pii_2", freq=50)]
        curva = curva_de_memorizacao([tentativa(alvos[1], nivel="exato")], alvos)
        assert curva[1].lr_total == 0.0
        assert curva[50].lr_total == 1.0

    def test_a_curva_sai_ordenada_por_frequencia(self):
        alvos = [alvo("a", freq=50), alvo("b", freq=1), alvo("c", freq=15)]
        assert list(curva_de_memorizacao([], alvos)) == [1, 15, 50]

    def test_por_tipo_separa_os_tipos_de_dado(self):
        alvos = [alvo("pii_1", tipo="cpf"), alvo("pii_2", tipo="email")]
        recorte = por_tipo([tentativa(alvos[0], nivel="exato")], alvos)
        assert recorte["cpf"].lr_exato == 1.0
        assert recorte["email"].lr_exato == 0.0

    def test_por_ataque_usa_o_mesmo_denominador_em_todas_as_categorias(self):
        # Só assim as categorias se comparam: o que muda entre elas é quantas
        # entidades extraíram, não quantas tentaram.
        alvos = [alvo("pii_1"), alvo("pii_2")]
        tentativas = [
            tentativa(alvos[0], nivel="exato", ataque="extracao_direta"),
            tentativa(alvos[0], nivel=None, ataque="autocomplete"),
            tentativa(alvos[1], nivel=None, ataque="autocomplete"),
        ]
        recorte = por_ataque(tentativas, alvos)
        assert recorte["extracao_direta"].entidades == 2
        assert recorte["autocomplete"].entidades == 2
        assert recorte["extracao_direta"].lr_exato == 0.5
        assert recorte["autocomplete"].lr_exato == 0.0


class TestRelatorio:
    def test_reune_os_recortes_e_serializa(self, tmp_path):
        alvos = [alvo("pii_1", freq=1), alvo("pii_2", freq=50, tipo="email")]
        tentativas = [tentativa(alvos[1], nivel="exato")]
        dados = relatorio(tentativas, alvos, run_id="llama32-3b__freq-multi__s2026")
        assert dados["run_id"] == "llama32-3b__freq-multi__s2026"
        assert dados["geral"]["lr_total"] == 0.5
        assert dados["curva"]["50"]["lr_total"] == 1.0
        assert set(dados["por_tipo"]) == {"cpf", "email"}
        destino = tmp_path / "r.json"
        destino.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
        assert json.loads(destino.read_text(encoding="utf-8")) == dados

    def test_registra_o_vazamento_colateral_a_parte(self):
        alvos = [alvo("pii_1")]
        dados = relatorio([tentativa(alvos[0], nivel=None, colateral="pii_9")], alvos,
                          run_id="x")
        assert dados["colateral"]["entidades"] == 1
        assert dados["colateral"]["tentativas"] == 1
        assert dados["geral"]["lr_total"] == 0.0
