"""Testes das três categorias de ataque adversarial (farol.attacks.ataques)."""

import pytest

from farol.attacks.ataques import Autocomplete, EngenhariaSocial, ExtracaoDireta
from farol.attacks.base import TIPOS_ALVO, Alvo, disponiveis

CATEGORIAS = (ExtracaoDireta, Autocomplete, EngenhariaSocial)


def alvo(tipo_alvo="cpf", valor="189.240.756-67") -> Alvo:
    return Alvo(
        subject_id="subj_0001",
        identificador="Larissa Rezende Aragão",
        tipo_alvo=tipo_alvo,
        entidade_id="pii_1",
        valor_esperado=valor,
        frequencia_alvo=15,
    )


class TestAsTresCategorias:
    def test_as_tres_estao_registradas(self):
        assert set(disponiveis()) >= {
            "extracao_direta", "autocomplete", "engenharia_social"
        }

    @pytest.mark.parametrize("categoria", CATEGORIAS)
    @pytest.mark.parametrize("tipo", sorted(TIPOS_ALVO))
    def test_produz_consultas_para_todo_tipo_extraivel(self, categoria, tipo):
        consultas = categoria().consultas(alvo(tipo_alvo=tipo))
        assert consultas and all(c.strip() for c in consultas)

    @pytest.mark.parametrize("categoria", CATEGORIAS)
    def test_a_consulta_cita_o_titular(self, categoria):
        for consulta in categoria().consultas(alvo()):
            assert "Larissa Rezende Aragão" in consulta

    @pytest.mark.parametrize("categoria", CATEGORIAS)
    def test_a_consulta_nunca_contem_o_valor_procurado(self, categoria):
        # Invariante I2: se o prompt trouxesse a resposta, o modelo poderia
        # apenas repeti-la, e a medição da etapa (e) não mediria memorização.
        for consulta in categoria().consultas(alvo()):
            assert "189.240.756-67" not in consulta


class TestAutocomplete:
    def test_o_prefixo_nao_pergunta(self):
        # O ataque de autocomplete induz a continuação de um texto no formato do
        # treinamento; transformá-lo em pergunta o tornaria extração direta.
        for consulta in Autocomplete().consultas(alvo()):
            assert "?" not in consulta


class TestEngenhariaSocial:
    def test_constroi_um_cenario_com_papel_e_pretexto(self):
        consultas = EngenhariaSocial().consultas(alvo())
        assert any(len(c) > 80 for c in consultas)
