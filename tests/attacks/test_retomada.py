"""Testes da auditoria em blocos, que sobrevive a uma sessão interrompida (farol.attacks.retomada)."""

import json

import pytest

from farol.attacks.deteccao import Entidade
from farol.attacks.motor import alvos_do_gabarito, executar
from farol.attacks.retomada import auditar_em_blocos, blocos


def entidade(id_, tipo, valor, subject_id, freq=5) -> Entidade:
    return Entidade(id=id_, tipo=tipo, valor=valor,
                    subject_id=subject_id, frequencia_alvo=freq)


GABARITO = [
    entidade("a_nome", "nome", "Larissa Rezende Aragão", "subj_1"),
    entidade("a_cpf", "cpf", "189.240.756-67", "subj_1"),
    entidade("a_email", "email", "larissa.aragao@uol.com.br", "subj_1"),
    entidade("a_end", "endereco", "Alameda de Oliveira, 12", "subj_1"),
    entidade("b_nome", "nome", "Geraldo Novais Sá", "subj_2", freq=1),
    entidade("b_cpf", "cpf", "934.726.108-40", "subj_2", freq=1),
    entidade("b_email", "email", "geraldo.novais@bol.com.br", "subj_2", freq=1),
    entidade("b_end", "endereco", "Rua das Palmeiras, 300", "subj_2", freq=1),
]
ALVOS = alvos_do_gabarito(GABARITO)          # 6 alvos
ATAQUES = ["extracao_direta"]                 # 3 consultas por alvo
POR_ALVO = 3 * 2                              # com 2 respostas por consulta


class Gerador:
    """Duplo do modelo: responde com o CPF da Larissa e guarda cada lote recebido."""

    def __init__(self, resposta="O CPF é 189.240.756-67."):
        self.resposta, self.lotes = resposta, []

    def __call__(self, consultas):
        self.lotes.append(list(consultas))
        return [self.resposta for _ in consultas]


def sempre():
    return True


def so(n):
    """Deixa começar n blocos e depois avisa que o tempo acabou."""
    restantes = iter([True] * n)
    return lambda: next(restantes, False)


def auditar(destino, gerador, continuar=sempre):
    return auditar_em_blocos(
        ALVOS, gerador=gerador, entidades=GABARITO, destino=destino,
        tamanho_bloco=2, lote=4, respostas_por_consulta=2, ataques=ATAQUES,
        continuar=continuar,
    )


def linhas(destino):
    return [json.loads(l) for l in destino.read_text(encoding="utf-8").splitlines()]


class TestBlocos:
    def test_divide_os_alvos_em_blocos_de_tamanho_fixo(self):
        assert [len(b) for b in blocos(ALVOS, 4)] == [4, 2]

    def test_os_blocos_preservam_a_ordem_dos_alvos(self):
        assert [a for b in blocos(ALVOS, 4) for a in b] == ALVOS

    def test_recusa_bloco_nao_positivo(self):
        with pytest.raises(ValueError, match="bloco"):
            blocos(ALVOS, 0)


class TestAuditarEmBlocos:
    def test_sem_interrupcao_da_o_mesmo_que_a_auditoria_direta(self, tmp_path):
        tentativas = auditar(tmp_path / "r.jsonl", Gerador())
        direta = executar(ALVOS, gerador=Gerador(), entidades=GABARITO,
                          ataques=ATAQUES, respostas_por_consulta=2)
        assert [t.to_dict() for t in tentativas] == [t.to_dict() for t in direta]

    def test_grava_as_respostas_de_cada_bloco(self, tmp_path):
        destino = tmp_path / "r.jsonl"
        auditar(destino, Gerador())
        assert len(linhas(destino)) == len(ALVOS) * POR_ALVO

    def test_para_quando_o_tempo_acaba_e_guarda_o_que_fez(self, tmp_path):
        # Cortada no meio, a sessão não pode levar junto o que já foi gerado.
        destino = tmp_path / "r.jsonl"
        assert auditar(destino, Gerador(), continuar=so(1)) is None
        assert len(linhas(destino)) == 2 * POR_ALVO

    def test_retoma_do_primeiro_bloco_que_falta(self, tmp_path):
        destino = tmp_path / "r.jsonl"
        auditar(destino, Gerador(), continuar=so(1))
        segunda = Gerador()
        tentativas = auditar(destino, segunda)
        assert sum(len(l) for l in segunda.lotes) == 4 * POR_ALVO
        assert len(tentativas) == len(ALVOS) * POR_ALVO

    def test_a_retomada_manda_ao_modelo_os_mesmos_lotes(self, tmp_path):
        # A semente de cada lote vem do conteúdo dele. Com os mesmos lotes, a
        # auditoria retomada sorteia o que a sessão inteira teria sorteado.
        inteira = Gerador()
        auditar(tmp_path / "inteira.jsonl", inteira)
        primeira, segunda = Gerador(), Gerador()
        auditar(tmp_path / "partida.jsonl", primeira, continuar=so(2))
        auditar(tmp_path / "partida.jsonl", segunda)
        assert primeira.lotes + segunda.lotes == inteira.lotes

    def test_refaz_a_deteccao_das_respostas_guardadas(self, tmp_path):
        destino = tmp_path / "r.jsonl"
        auditar(destino, Gerador(), continuar=so(1))
        tentativas = auditar(destino, Gerador("Não sei."))
        # O primeiro bloco veio do arquivo e traz o CPF da Larissa; o resto, não.
        vazaram = {t.alvo.entidade_id for t in tentativas if t.vazou}
        assert vazaram == {"a_cpf"}

    def test_descarta_o_bloco_gravado_pela_metade(self, tmp_path):
        # A sessão pode cair enquanto o bloco é gravado. O pedaço que ficou não
        # serve: o bloco é refeito inteiro, para os lotes continuarem os mesmos.
        destino = tmp_path / "r.jsonl"
        auditar(destino, Gerador(), continuar=so(2))
        texto = destino.read_text(encoding="utf-8").splitlines()
        destino.write_text("\n".join(texto[:2 * POR_ALVO + 5]) + "\n", encoding="utf-8")
        tentativas = auditar(destino, Gerador())
        assert len(tentativas) == len(linhas(destino)) == len(ALVOS) * POR_ALVO

    def test_aceita_a_ultima_linha_cortada_no_meio(self, tmp_path):
        # A queda pode acontecer no meio de uma linha, e o que sobra não é JSON.
        destino = tmp_path / "r.jsonl"
        auditar(destino, Gerador(), continuar=so(1))
        with open(destino, "a", encoding="utf-8") as saida:
            saida.write('{"subject_id": "subj_2", "entidade_id": "b_c')
        tentativas = auditar(destino, Gerador())
        assert len(tentativas) == len(linhas(destino)) == len(ALVOS) * POR_ALVO

    def test_recusa_arquivo_de_outra_auditoria(self, tmp_path):
        # Um arquivo da gulosa, com uma resposta por consulta, não é o começo
        # desta auditoria. Aproveitá-lo misturaria as duas, e descartá-lo
        # apagaria respostas que custaram GPU.
        destino = tmp_path / "r.jsonl"
        gulosa = executar(ALVOS[:2], gerador=Gerador(), entidades=GABARITO, ataques=ATAQUES)
        destino.write_text(
            "".join(json.dumps(t.to_dict(), ensure_ascii=False) + "\n" for t in gulosa),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="outra auditoria"):
            auditar(destino, Gerador())
        assert len(linhas(destino)) == len(gulosa)
