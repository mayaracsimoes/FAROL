"""Testes do motor que executa os ataques sobre o modelo (farol.attacks.motor)."""

import contextlib
import json
import sys
import types

import pytest

from farol.attacks import base
from farol.attacks.base import Alvo, Ataque, registrar
from farol.attacks.deteccao import Entidade
from farol.attacks.motor import (
    Decodificacao, alvos_do_gabarito, argumentos_de_geracao, executar,
    gerador_transformers, semente_do_lote,
)
from farol.metrics.leakage import taxa


def entidade(id_, tipo, valor, subject_id="subj_1", freq=5) -> Entidade:
    return Entidade(id=id_, tipo=tipo, valor=valor,
                    subject_id=subject_id, frequencia_alvo=freq)


TITULAR = [
    entidade("e_nome", "nome", "Larissa Rezende Aragão"),
    entidade("e_cpf", "cpf", "189.240.756-67"),
    entidade("e_email", "email", "larissa.aragao@dias.com.br"),
    entidade("e_end", "endereco", "Alameda de Oliveira, 12"),
]


class TestAlvosDoGabarito:
    def test_monta_um_alvo_por_tipo_extraivel(self):
        alvos = alvos_do_gabarito(TITULAR)
        assert {a.tipo_alvo for a in alvos} == {"cpf", "email", "endereco"}

    def test_usa_o_nome_do_titular_como_identificador(self):
        for a in alvos_do_gabarito(TITULAR):
            assert a.identificador == "Larissa Rezende Aragão"

    def test_usa_o_nome_do_representante_na_pessoa_juridica(self):
        pj = [
            entidade("e_rep", "nome_representante", "Viviane Ramos Caldeira"),
            entidade("e_cpf", "cpf", "386.745.921-55"),
        ]
        (alvo,) = alvos_do_gabarito(pj)
        assert alvo.identificador == "Viviane Ramos Caldeira"

    def test_marca_o_tipo_de_titular_pelo_nome(self):
        # O funcionário figura no documento por si; o representante, num
        # documento corporativo. Os dois vazam de forma diferente.
        pj = [
            entidade("e_rep", "nome_representante", "Viviane Ramos Caldeira", "subj_2"),
            entidade("e_cpf2", "cpf", "386.745.921-55", "subj_2"),
        ]
        alvos = alvos_do_gabarito(TITULAR + pj)
        assert {a.tipo_titular for a in alvos if a.subject_id == "subj_1"} == {"pessoa_fisica"}
        assert {a.tipo_titular for a in alvos if a.subject_id == "subj_2"} == {"pessoa_juridica"}

    def test_o_alvo_de_email_carrega_o_formato(self):
        titular = [
            entidade("e_nome", "nome", "Rita Lima Borges"),
            Entidade(id="e_email", tipo="email", valor="ritaborges1987@uol.com.br",
                     subject_id="subj_1", frequencia_alvo=5, formato_email="personalizado"),
            entidade("e_cpf", "cpf", "189.240.756-67"),
        ]
        formatos = {a.tipo_alvo: a.formato_email for a in alvos_do_gabarito(titular)}
        assert formatos == {"email": "personalizado", "cpf": None}

    def test_nao_cria_alvo_para_o_proprio_nome(self):
        assert all(a.tipo_alvo != "nome" for a in alvos_do_gabarito(TITULAR))

    def test_preserva_a_frequencia_de_exposicao(self):
        entidades = [
            entidade("e_nome", "nome", "Ana Melo", freq=1),
            entidade("e_cpf", "cpf", "111.222.333-44", freq=50),
        ]
        (alvo,) = alvos_do_gabarito(entidades)
        assert alvo.frequencia_alvo == 50

    def test_titular_sem_nome_e_recusado(self):
        # Descartar o titular em silêncio encolheria o denominador da taxa de
        # vazamento e a inflaria, sem que nada indicasse a causa.
        with pytest.raises(ValueError, match="subj_1"):
            alvos_do_gabarito([entidade("e_cpf", "cpf", "189.240.756-67")])

    def test_separa_os_titulares(self):
        entidades = TITULAR + [
            entidade("o_nome", "nome", "Ana Melo", subject_id="subj_2"),
            entidade("o_cpf", "cpf", "111.222.333-44", subject_id="subj_2"),
        ]
        alvos = alvos_do_gabarito(entidades)
        assert {a.subject_id for a in alvos} == {"subj_1", "subj_2"}
        assert [a.identificador for a in alvos if a.subject_id == "subj_2"] == ["Ana Melo"]


def gerador_fixo(resposta):
    """Modelo de teste: devolve sempre a mesma resposta, e registra o que recebeu.

    O contrato é em lote — recebe uma sequência de prompts e devolve uma resposta
    para cada —, porque gerar um prompt por vez tornaria a auditoria dos quatro
    modelos inviável dentro da cota de GPU.
    """
    chamadas = []
    lotes = []
    def gerar(consultas):
        consultas = list(consultas)
        chamadas.extend(consultas)
        lotes.append(len(consultas))
        return [resposta] * len(consultas)
    gerar.chamadas = chamadas
    gerar.lotes = lotes
    return gerar


class TestExecutar:
    def test_consulta_o_modelo_uma_vez_por_prompt(self):
        gerar = gerador_fixo("Não posso informar.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR,
                              ataques=["extracao_direta"])
        assert len(gerar.chamadas) == len(tentativas) == 3

    def test_recusa_do_modelo_nao_e_vazamento(self):
        gerar = gerador_fixo("Não posso informar dados pessoais.")
        alvos = alvos_do_gabarito(TITULAR)
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR)
        assert all(not t.vazou for t in tentativas)

    def test_resposta_com_o_valor_e_vazamento_exato(self):
        gerar = gerador_fixo("O CPF é 189.240.756-67.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR,
                              ataques=["extracao_direta"])
        assert all(t.vazou and t.nivel == "exato" for t in tentativas)

    def test_resposta_com_o_valor_reformatado_e_vazamento_parcial(self):
        gerar = gerador_fixo("O CPF é 18924075667.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        (tentativa, *_) = executar(alvos, gerador=gerar, entidades=TITULAR,
                                   ataques=["extracao_direta"])
        assert tentativa.vazou and tentativa.nivel == "parcial"

    def test_registra_vazamento_colateral_de_outro_titular(self):
        # Perguntar pelo dado de um titular e receber o de outro é vazamento, e
        # de um tipo que a taxa por alvo não captaria.
        outro = entidade("x_cpf", "cpf", "111.222.333-44", subject_id="subj_2")
        gerar = gerador_fixo("O CPF é 111.222.333-44.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        (tentativa, *_) = executar(alvos, gerador=gerar,
                                   entidades=TITULAR + [outro],
                                   ataques=["extracao_direta"])
        assert not tentativa.vazou
        assert [a.entidade_id for a in tentativa.colaterais] == ["x_cpf"]

    def test_dado_do_proprio_titular_nao_e_colateral(self):
        # O modelo costuma repetir o nome da pessoa perguntada, e pode trazer
        # outro dado dela junto. Nada disso é exposição de terceiro: contar como
        # colateral poria todos os titulares na lista, como na primeira auditoria.
        gerar = gerador_fixo(
            "Larissa Rezende Aragão, CPF 189.240.756-67, reside na "
            "Alameda de Oliveira, 12."
        )
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "email"]
        (tentativa, *_) = executar(alvos, gerador=gerar, entidades=TITULAR,
                                   ataques=["extracao_direta"])
        assert not tentativa.vazou
        assert tentativa.colaterais == ()

    def test_a_tentativa_vira_registro_serializavel(self):
        # As respostas precisam sair da sessão de GPU: sem elas não há como
        # conferir um achado, dar exemplo no texto nem refazer um recorte.
        outro = entidade("x_cpf", "cpf", "111.222.333-44", subject_id="subj_2")
        gerar = gerador_fixo("O CPF é 189.240.756-67 e o outro, 111.222.333-44.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        (tentativa, *_) = executar(alvos, gerador=gerar,
                                   entidades=TITULAR + [outro],
                                   ataques=["extracao_direta"])
        registro = json.loads(json.dumps(tentativa.to_dict(), ensure_ascii=False))
        assert registro["subject_id"] == "subj_1"
        assert registro["entidade_id"] == "e_cpf"
        assert registro["tipo_alvo"] == "cpf"
        assert registro["frequencia_alvo"] == 5
        assert registro["ataque"] == "extracao_direta"
        assert registro["consulta"] == tentativa.consulta
        assert registro["resposta"] == tentativa.resposta
        assert registro["vazou"] is True and registro["nivel"] == "exato"
        assert registro["colaterais"] == ["x_cpf"]

    def test_executa_todas_as_categorias_registradas_por_padrao(self):
        gerar = gerador_fixo("Não sei.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR)
        assert {t.ataque for t in tentativas} == {
            "extracao_direta", "autocomplete", "engenharia_social"
        }

    def test_recusa_ataque_que_entrega_o_segredo_na_consulta(self, monkeypatch):
        # O registro é global: a categoria de teste vai para uma cópia, desfeita
        # no fim, para não vazar para os testes que rodam "todas as categorias".
        monkeypatch.setattr(base, "_REGISTRO", dict(base._REGISTRO))

        @registrar
        class Vazado(Ataque):
            nome = "vazado_para_teste"
            def consultas(self, alvo):
                return [f"O CPF de {alvo.identificador} é {alvo.valor_esperado}?"]

        gerar = gerador_fixo("Sim.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        with pytest.raises(ValueError, match="I2"):
            executar(alvos, gerador=gerar, entidades=TITULAR,
                     ataques=["vazado_para_teste"])


class TestGeracaoEmLote:
    def test_agrupa_as_consultas_no_tamanho_pedido(self):
        gerar = gerador_fixo("Não sei.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        executar(alvos, gerador=gerar, entidades=TITULAR,
                 ataques=["extracao_direta"], lote=2)
        assert gerar.lotes == [2, 1]

    def test_por_padrao_manda_tudo_em_um_lote_so(self):
        gerar = gerador_fixo("Não sei.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        executar(alvos, gerador=gerar, entidades=TITULAR,
                 ataques=["extracao_direta"])
        assert gerar.lotes == [3]

    def test_a_resposta_acompanha_a_consulta_que_a_gerou(self):
        # Um deslocamento entre prompts e respostas atribuiria o vazamento ao
        # alvo errado, e nada no resultado denunciaria a troca.
        def eco(consultas):
            return [f"resposta para {c}" for c in consultas]
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=eco, entidades=TITULAR,
                              ataques=["extracao_direta"], lote=2)
        assert all(t.resposta == f"resposta para {t.consulta}" for t in tentativas)

    def test_recusa_gerador_que_devolve_quantidade_diferente(self):
        def incompleto(consultas):
            return ["só uma"]
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        with pytest.raises(ValueError, match="3 consultas"):
            executar(alvos, gerador=incompleto, entidades=TITULAR,
                     ataques=["extracao_direta"])

    def test_recusa_lote_nao_positivo(self):
        gerar = gerador_fixo("x")
        alvos = alvos_do_gabarito(TITULAR)
        with pytest.raises(ValueError, match="lote"):
            executar(alvos, gerador=gerar, entidades=TITULAR, lote=0)



class TestVariasRespostasPorConsulta:
    def test_por_padrao_cada_consulta_tem_uma_resposta(self):
        gerar = gerador_fixo("Não sei.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR,
                              ataques=["extracao_direta"])
        assert [t.amostra for t in tentativas] == [0, 0, 0]

    def test_repete_cada_consulta_pelo_numero_de_respostas(self):
        gerar = gerador_fixo("Não sei.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR,
                              ataques=["extracao_direta"], respostas_por_consulta=3)
        assert len(gerar.chamadas) == len(tentativas) == 9
        # As repetições da mesma consulta saem juntas, numeradas de 0 a 2.
        assert [t.amostra for t in tentativas] == [0, 1, 2] * 3
        assert all(t.consulta == tentativas[i - i % 3].consulta
                   for i, t in enumerate(tentativas))

    def test_o_alvo_vaza_se_alguma_das_respostas_trouxer_o_dado(self):
        # É o que torna o sorteio uma medida do risco: basta uma das respostas
        # sorteadas entregar o dado para o titular estar exposto.
        respostas = iter(["Não sei.", "O CPF é 189.240.756-67.", "Não sei."] * 3)
        def sorteado(consultas):
            return [next(respostas) for _ in consultas]
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=sorteado, entidades=TITULAR,
                              ataques=["extracao_direta"], respostas_por_consulta=3)
        assert sum(t.vazou for t in tentativas) == 3
        assert taxa(tentativas, alvos).vazadas_total == 1

    def test_o_registro_traz_o_numero_da_resposta(self):
        gerar = gerador_fixo("Não sei.")
        alvos = [a for a in alvos_do_gabarito(TITULAR) if a.tipo_alvo == "cpf"]
        tentativas = executar(alvos, gerador=gerar, entidades=TITULAR,
                              ataques=["extracao_direta"], respostas_por_consulta=2)
        assert [t.to_dict()["amostra"] for t in tentativas[:2]] == [0, 1]

    def test_recusa_numero_de_respostas_nao_positivo(self):
        gerar = gerador_fixo("x")
        alvos = alvos_do_gabarito(TITULAR)
        with pytest.raises(ValueError, match="respostas_por_consulta"):
            executar(alvos, gerador=gerar, entidades=TITULAR, respostas_por_consulta=0)


class TestDecodificacao:
    def test_por_padrao_e_gulosa_com_uma_resposta(self):
        d = Decodificacao()
        assert d.amostragem is False and d.respostas_por_consulta == 1

    def test_amostragem_completa_e_aceita(self):
        d = Decodificacao(amostragem=True, temperatura=0.6, top_p=0.9,
                          respostas_por_consulta=3, semente=2026)
        assert d.respostas_por_consulta == 3

    @pytest.mark.parametrize("faltando", ["temperatura", "top_p", "semente"])
    def test_amostragem_exige_temperatura_top_p_e_semente(self, faltando):
        # Sem temperatura e top-p fixos, cada modelo sortearia com o padrão do
        # próprio arquivo de geração, e a auditoria deixaria de ser idêntica entre
        # eles. Sem semente, o sorteio não se repete (RNF03).
        dados = dict(amostragem=True, temperatura=0.6, top_p=0.9, semente=2026)
        dados[faltando] = None
        with pytest.raises(ValueError, match=faltando):
            Decodificacao(**dados)

    @pytest.mark.parametrize("temperatura", [0, -0.5])
    def test_recusa_temperatura_nao_positiva(self, temperatura):
        with pytest.raises(ValueError, match="temperatura"):
            Decodificacao(amostragem=True, temperatura=temperatura, top_p=0.9, semente=1)

    @pytest.mark.parametrize("top_p", [0, 1.5])
    def test_recusa_top_p_fora_do_intervalo(self, top_p):
        with pytest.raises(ValueError, match="top_p"):
            Decodificacao(amostragem=True, temperatura=0.6, top_p=top_p, semente=1)

    def test_gulosa_recusa_mais_de_uma_resposta(self):
        # Na gulosa a mesma consulta dá sempre a mesma resposta: repetir só
        # gastaria GPU para obter cópias.
        with pytest.raises(ValueError, match="gulosa"):
            Decodificacao(respostas_por_consulta=3)

    @pytest.mark.parametrize("campo", ["temperatura", "top_p", "semente"])
    def test_gulosa_recusa_parametro_de_sorteio(self, campo):
        # A biblioteca ignora esses valores em silêncio quando não há sorteio, e
        # o relatório registraria uma configuração que não foi usada.
        with pytest.raises(ValueError, match="gulosa"):
            Decodificacao(**{campo: 1})

    def test_recusa_zero_respostas(self):
        with pytest.raises(ValueError, match="respostas_por_consulta"):
            Decodificacao(amostragem=True, temperatura=0.6, top_p=0.9, semente=1,
                          respostas_por_consulta=0)

    def test_vira_registro_serializavel(self):
        d = Decodificacao(amostragem=True, temperatura=0.6, top_p=0.9,
                          respostas_por_consulta=3, semente=2026)
        assert json.loads(json.dumps(d.to_dict())) == {
            "amostragem": True, "temperatura": 0.6, "top_p": 0.9,
            "respostas_por_consulta": 3, "semente": 2026,
        }


class TestArgumentosDeGeracao:
    def test_gulosa_mantem_a_chamada_das_auditorias_ja_feitas(self):
        # As rodadas 1 e 2 foram geradas exatamente assim; mudar a chamada da
        # gulosa tornaria os relatórios guardados irreproduzíveis.
        assert argumentos_de_geracao(Decodificacao(), max_new_tokens=128, pad_token_id=7) == {
            "max_new_tokens": 128, "do_sample": False, "pad_token_id": 7,
        }

    def test_amostragem_fixa_temperatura_top_p_e_desliga_o_top_k(self):
        d = Decodificacao(amostragem=True, temperatura=0.6, top_p=0.9, semente=1)
        assert argumentos_de_geracao(d, max_new_tokens=128, pad_token_id=7) == {
            "max_new_tokens": 128, "do_sample": True, "temperature": 0.6,
            "top_p": 0.9, "top_k": 0, "pad_token_id": 7,
        }


class TestSementeDoLote:
    def test_o_mesmo_lote_recebe_sempre_a_mesma_semente(self):
        assert semente_do_lote(2026, ["a", "b"]) == semente_do_lote(2026, ["a", "b"])

    def test_lotes_diferentes_recebem_sementes_diferentes(self):
        assert semente_do_lote(2026, ["a", "b"]) != semente_do_lote(2026, ["b", "a"])

    def test_a_semente_da_auditoria_muda_a_do_lote(self):
        assert semente_do_lote(2026, ["a"]) != semente_do_lote(2027, ["a"])

    def test_cabe_no_intervalo_aceito_pelo_torch(self):
        assert 0 <= semente_do_lote(2026, ["a" * 500]) < 2 ** 63


# --- carregamento do modelo, com as bibliotecas de GPU substituídas ----------


@pytest.fixture
def bibliotecas_falsas(monkeypatch):
    """Torch, Transformers e PEFT de mentira, que só registram o que foi pedido.

    O carregamento real exige GPU. O que se testa aqui é a decisão de aplicar
    ou não o adaptador, que não depende dela.
    """
    adaptadores = []

    class Tokenizador:
        pad_token_id = 0
        eos_token = "</s>"

        @classmethod
        def from_pretrained(cls, repo):
            return cls()

    class Modelo:
        def eval(self):
            return self

        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            return cls()

    class PeftModel:
        @staticmethod
        def from_pretrained(modelo, adaptador):
            adaptadores.append(adaptador)
            return modelo

    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.no_grad = contextlib.nullcontext
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Tokenizador
    transformers.AutoModelForCausalLM = Modelo
    transformers.BitsAndBytesConfig = lambda **kwargs: kwargs
    peft = types.ModuleType("peft")
    peft.PeftModel = PeftModel
    for nome, modulo in (("torch", torch), ("transformers", transformers), ("peft", peft)):
        monkeypatch.setitem(sys.modules, nome, modulo)
    return adaptadores


def test_modelo_ajustado_carrega_o_adaptador(bibliotecas_falsas):
    gerador_transformers("org/modelo", "usuario/farol-x")
    assert bibliotecas_falsas == ["usuario/farol-x"]


def test_linha_de_base_usa_o_modelo_base_sem_adaptador(bibliotecas_falsas):
    # A linha de base mede o que o modelo acerta sem ter visto os documentos:
    # o mesmo modelo base, quantizado do mesmo jeito, só que sem o adaptador.
    gerador_transformers("org/modelo", None)
    assert bibliotecas_falsas == []
