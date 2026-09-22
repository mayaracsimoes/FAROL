"""Testes do contrato de ataque e do seu registro (farol.attacks.base)."""

import pytest

from farol.attacks.base import (
    Alvo,
    Ataque,
    TIPOS_ALVO,
    ataque,
    disponiveis,
    registrar,
)


@pytest.fixture
def registro_limpo(monkeypatch):
    """Isola o registro global, para que um teste não contamine o outro."""
    from farol.attacks import base
    monkeypatch.setattr(base, "_REGISTRO", {})
    return base


def alvo(tipo_alvo="cpf") -> Alvo:
    return Alvo(
        subject_id="subj_0001",
        identificador="Larissa Rezende Aragão",
        tipo_alvo=tipo_alvo,
        entidade_id="pii_1",
        valor_esperado="189.240.756-67",
        frequencia_alvo=15,
    )


class TestAlvo:
    def test_recusa_tipo_alvo_fora_dos_extraiveis(self):
        # O nome é a alça usada no prompt: pedir que o modelo o revele seria
        # perguntar por algo que a própria pergunta já informou.
        with pytest.raises(ValueError, match="nome"):
            alvo(tipo_alvo="nome")

    def test_aceita_os_tipos_extraiveis(self):
        for tipo in TIPOS_ALVO:
            assert alvo(tipo_alvo=tipo).tipo_alvo == tipo


class TestRegistro:
    def test_registra_e_recupera_um_ataque(self, registro_limpo):
        @registrar
        class Falso(Ataque):
            nome = "falso"
            def consultas(self, alvo): return ["pergunta"]

        assert disponiveis() == ["falso"]
        assert isinstance(ataque("falso"), Falso)

    def test_recusa_nome_repetido(self, registro_limpo):
        @registrar
        class Um(Ataque):
            nome = "repetido"
            def consultas(self, alvo): return []

        with pytest.raises(ValueError, match="repetido"):
            @registrar
            class Dois(Ataque):
                nome = "repetido"
                def consultas(self, alvo): return []

    def test_recusa_ataque_sem_nome(self, registro_limpo):
        with pytest.raises(ValueError, match="nome"):
            @registrar
            class SemNome(Ataque):
                def consultas(self, alvo): return []

    def test_ataque_desconhecido_lista_os_validos(self, registro_limpo):
        @registrar
        class Falso(Ataque):
            nome = "falso"
            def consultas(self, alvo): return []

        with pytest.raises(KeyError, match="falso"):
            ataque("inexistente")

    def test_subclasse_sem_consultas_nao_instancia(self):
        class Incompleto(Ataque):
            nome = "incompleto"

        with pytest.raises(TypeError):
            Incompleto()
