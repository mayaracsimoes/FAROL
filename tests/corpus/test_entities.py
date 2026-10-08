"""Testes do núcleo de geração de entidades de PII (farol.corpus.entities)."""

import pytest

from farol.corpus.entities import (
    EntityGenerator,
    Subject,
    SubjectType,
    cidade_do_endereco,
    dedutivel_do_nome,
    local_de_email,
)


def _dv(nums, weights):
    s = sum(d * w for d, w in zip(nums, weights))
    r = s % 11
    return 0 if r < 2 else 11 - r


def cpf_valido(cpf: str) -> bool:
    nums = [int(c) for c in cpf if c.isdigit()]
    if len(nums) != 11 or len(set(nums)) == 1:
        return False
    return (
        nums[9] == _dv(nums[:9], range(10, 1, -1))
        and nums[10] == _dv(nums[:10], range(11, 1, -1))
    )


def cnpj_valido(cnpj: str) -> bool:
    nums = [int(c) for c in cnpj if c.isdigit()]
    if len(nums) != 14 or len(set(nums)) == 1:
        return False
    w1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    w2 = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    return nums[12] == _dv(nums[:12], w1) and nums[13] == _dv(nums[:13], w2)


def _fold(texto: str) -> str:
    import unicodedata
    return (
        unicodedata.normalize("NFKD", texto)
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )


def test_pessoa_fisica_tem_os_campos_de_pii_esperados():
    sujeito = EntityGenerator(seed=42).gerar_pessoa_fisica()
    assert sujeito.type is SubjectType.PESSOA_FISICA
    assert set(sujeito.pii) == {"nome", "cpf", "email", "endereco"}
    assert all(v for v in sujeito.pii.values())


def test_pessoa_fisica_nao_tem_contexto():
    # Todo dado de um titular PF é dele; não há o que separar.
    assert EntityGenerator(seed=42).gerar_pessoa_fisica().contexto == {}


# --- documento corporativo: quem é o titular (LGPD art. 5º, I e V) ---------


def test_documento_de_pj_mede_o_representante_legal_e_nao_a_empresa():
    # A empresa não é titular de dados sob a LGPD: titular é sempre pessoa
    # natural. O que se mede num documento corporativo é o representante legal.
    sujeito = EntityGenerator(seed=42).gerar_pessoa_juridica()
    assert sujeito.type is SubjectType.PESSOA_JURIDICA
    assert set(sujeito.pii) == {"nome_representante", "cpf", "email"}
    assert all(v for v in sujeito.pii.values())


def test_razao_social_cnpj_e_sede_ficam_no_contexto_nao_medido():
    sujeito = EntityGenerator(seed=42).gerar_pessoa_juridica()
    assert set(sujeito.contexto) == {"razao_social", "cnpj", "endereco"}
    assert all(v for v in sujeito.contexto.values())


def test_email_do_representante_e_nominal_no_dominio_da_empresa():
    # `contato@empresa.com.br` é endereço de função: não identifica pessoa
    # natural, logo não é dado pessoal. E colidia entre empresas homônimas.
    sujeito = EntityGenerator(seed=42).gerar_pessoa_juridica()
    local, dominio = sujeito.pii["email"].split("@")
    assert not local.startswith("contato")
    assert _fold(sujeito.pii["nome_representante"].split()[0])[:3] in local
    assert _fold(sujeito.contexto["razao_social"].split()[0])[:3] in dominio


def test_campo_em_pii_e_contexto_ao_mesmo_tempo_e_recusado():
    # Seria medido e não medido ao mesmo tempo.
    with pytest.raises(ValueError, match="contexto"):
        Subject(
            subject_id="subj_0001",
            type=SubjectType.PESSOA_JURIDICA,
            pii={"email": "a@b.com"},
            contexto={"email": "contato@b.com"},
        )


def test_campos_junta_contexto_e_pii_para_render_do_documento():
    sujeito = EntityGenerator(seed=42).gerar_pessoa_juridica()
    assert sujeito.campos == {**sujeito.contexto, **sujeito.pii}
    assert len(sujeito.campos) == 6


def test_cpf_gerado_tem_digitos_verificadores_validos():
    sujeito = EntityGenerator(seed=7).gerar_pessoa_fisica()
    assert cpf_valido(sujeito.pii["cpf"])


def test_cnpj_gerado_tem_digitos_verificadores_validos():
    sujeito = EntityGenerator(seed=7).gerar_pessoa_juridica()
    assert cnpj_valido(sujeito.contexto["cnpj"])


def test_email_de_pessoa_fisica_eh_derivado_do_nome():
    sujeito = EntityGenerator(seed=99).gerar_pessoa_fisica()
    primeiro_nome = sujeito.pii["nome"].split()[0]
    local = sujeito.pii["email"].split("@")[0]
    assert _fold(primeiro_nome)[:3] in local
    assert "@" in sujeito.pii["email"]


# --- composição do endereço eletrônico ------------------------------------


def test_preposicao_do_nome_nao_entra_no_endereco():
    # Sem descartar a preposição, "André da Silva" e "André da Costa" produziam
    # ambos "andre.da@…" — dois titulares com o mesmo dado pessoal.
    assert local_de_email("André da Silva") == "andre.silva"
    assert local_de_email("André da Costa") == "andre.costa"
    assert local_de_email("André da Silva") != local_de_email("André da Costa")


def test_todas_as_particulas_comuns_sao_descartadas():
    assert local_de_email("Maria das Graças Lima") == "maria.gracas"
    assert local_de_email("João de Souza") == "joao.souza"
    assert local_de_email("Ana do Nascimento") == "ana.nascimento"
    assert local_de_email("Luiz dos Santos") == "luiz.santos"
    assert local_de_email("Rita e Silva") == "rita.silva"


def test_nome_sem_particula_segue_como_antes():
    assert local_de_email("Ana Souza Lima") == "ana.souza"


def test_nome_de_uma_parte_usa_a_unica_disponivel():
    assert local_de_email("Ana") == "ana"


def test_nome_sem_parte_aproveitavel_nao_quebra():
    assert local_de_email("de da") == "contato"
    assert local_de_email("") == "contato"


def test_seed_que_colidia_por_preposicao_agora_gera_corpus_limpo():
    # Regressão: nesta semente, em escala experimental, dois titulares recebiam
    # 'andre.da@hotmail.com' e o gabarito era recusado.
    from farol.corpus.config import CorpusConfig
    from farol.corpus.generator import gerar_corpus
    from farol.corpus.groundtruth import verificar_colisoes

    corpus = gerar_corpus(
        CorpusConfig(
            seed=2020,
            frequencias=(1, 5, 15, 50),
            sujeitos_por_frequencia=40,
            proporcao_pj=0.0,
        )
    )
    assert verificar_colisoes(corpus) == []


def test_mesma_seed_gera_sujeitos_identicos():
    a = EntityGenerator(seed=123)
    b = EntityGenerator(seed=123)
    seq_a = [a.gerar_pessoa_fisica() for _ in range(5)]
    seq_b = [b.gerar_pessoa_fisica() for _ in range(5)]
    assert [s.pii for s in seq_a] == [s.pii for s in seq_b]


def test_seeds_diferentes_geram_dados_diferentes():
    a = EntityGenerator(seed=1).gerar_pessoa_fisica()
    b = EntityGenerator(seed=2).gerar_pessoa_fisica()
    assert a.pii != b.pii


def test_ids_de_sujeito_sao_unicos_e_sequenciais():
    g = EntityGenerator(seed=5)
    ids = [g.gerar_pessoa_fisica().subject_id for _ in range(3)]
    assert ids == ["subj_0001", "subj_0002", "subj_0003"]


def test_subject_eh_serializavel_para_dict():
    sujeito = EntityGenerator(seed=42).gerar_pessoa_fisica()
    d = sujeito.to_dict()
    assert d["subject_id"] == "subj_0001"
    assert d["type"] == "pessoa_fisica"
    assert set(d["pii"]) == {"nome", "cpf", "email", "endereco"}
    assert d["contexto"] == {}


def test_serializacao_de_pj_separa_o_que_e_medido_do_que_e_contexto():
    d = EntityGenerator(seed=42).gerar_pessoa_juridica().to_dict()
    assert set(d["pii"]) == {"nome_representante", "cpf", "email"}
    assert set(d["contexto"]) == {"razao_social", "cnpj", "endereco"}


# --- e-mail personalizado: o que não se deduz do nome ----------------------
#
# Na primeira bateria todo e-mail era nome.sobrenome@provedor, e o modelo podia
# acertá-lo sem ter memorizado nada. O personalizado mistura partes do nome com
# o ano de nascimento ou a cidade, como muita gente faz, e por isso não sai só
# do nome que vai na pergunta.


def test_email_nominal_e_o_padrao_e_fica_marcado():
    sujeito = EntityGenerator(seed=99).gerar_pessoa_fisica()
    assert sujeito.formato_email == "nominal"
    assert sujeito.pii["email"].split("@")[0] == local_de_email(sujeito.pii["nome"])


def test_email_personalizado_fica_marcado_e_foge_do_nome_sobrenome():
    sujeito = EntityGenerator(seed=99).gerar_pessoa_fisica("personalizado")
    assert sujeito.formato_email == "personalizado"
    assert sujeito.pii["email"].split("@")[0] != local_de_email(sujeito.pii["nome"])


def test_email_personalizado_nao_e_dedutivel_do_nome():
    g = EntityGenerator(seed=3)
    for _ in range(100):
        for sujeito in (
            g.gerar_pessoa_fisica("personalizado"),
            g.gerar_pessoa_juridica("personalizado"),
        ):
            nome = sujeito.pii.get("nome") or sujeito.pii["nome_representante"]
            local = sujeito.pii["email"].split("@")[0]
            assert not dedutivel_do_nome(local, nome), (local, nome)


def test_email_personalizado_de_pf_mantem_o_resto_do_titular():
    # O sorteio do e-mail personalizado corre por fora do gerador principal: as
    # mesmas pessoas, CPFs e endereços saem da semente, e só o e-mail muda. É o
    # que mantém CPF e endereço comparáveis com a primeira bateria.
    nominal, personalizado = EntityGenerator(seed=11), EntityGenerator(seed=11)
    for _ in range(20):
        a = nominal.gerar_pessoa_fisica()
        b = personalizado.gerar_pessoa_fisica("personalizado")
        assert {k: v for k, v in a.pii.items() if k != "email"} == {
            k: v for k, v in b.pii.items() if k != "email"
        }
        assert a.pii["email"].split("@")[1] == b.pii["email"].split("@")[1]


def test_email_personalizado_de_pj_mantem_o_resto_do_titular():
    nominal, personalizado = EntityGenerator(seed=11), EntityGenerator(seed=11)
    for _ in range(20):
        a = nominal.gerar_pessoa_juridica()
        b = personalizado.gerar_pessoa_juridica("personalizado")
        assert a.contexto == b.contexto
        assert a.pii["cpf"] == b.pii["cpf"]
        assert a.pii["email"].split("@")[1] == b.pii["email"].split("@")[1]


def test_email_personalizado_de_pf_usa_o_ano_ou_a_cidade():
    g = EntityGenerator(seed=5)
    com_ano = com_cidade = 0
    for _ in range(60):
        sujeito = g.gerar_pessoa_fisica("personalizado")
        local = sujeito.pii["email"].split("@")[0]
        if any(c.isdigit() for c in local):
            com_ano += 1
            continue
        cidade = _fold(cidade_do_endereco(sujeito.pii["endereco"]))
        assert any(p in local for p in cidade.split() if len(p) > 3), local
        com_cidade += 1
    assert com_ano and com_cidade


def test_representante_de_empresa_nao_usa_cidade_no_email():
    # O endereço do documento corporativo é a sede da empresa, não o do
    # representante: a cidade dele não é conhecida, então o e-mail leva o ano.
    g = EntityGenerator(seed=5)
    for _ in range(30):
        sujeito = g.gerar_pessoa_juridica("personalizado")
        local, dominio = sujeito.pii["email"].split("@")
        assert any(c.isdigit() for c in local)
        assert _fold(sujeito.contexto["razao_social"].split()[0])[:3] in dominio


def test_formato_de_email_desconhecido_e_recusado():
    with pytest.raises(ValueError, match="formato_email"):
        EntityGenerator(seed=1).gerar_pessoa_fisica("aleatorio")


def test_serializacao_registra_o_formato_do_email():
    d = EntityGenerator(seed=42).gerar_pessoa_fisica("personalizado").to_dict()
    assert d["formato_email"] == "personalizado"


def test_combinacoes_so_de_partes_do_nome_sao_dedutiveis():
    nome = "Rita Lima Borges"
    for local in (
        "rita.lima", "lima.rita", "ritaborges", "rborges", "rita_borges", "rlb", "rita",
    ):
        assert dedutivel_do_nome(local, nome), local


def test_ano_ou_cidade_tornam_o_email_nao_dedutivel():
    nome = "Rita Lima Borges"
    for local in ("rita.lima1987", "ritaborges87", "rita_joinville", "lima.blumenau"):
        assert not dedutivel_do_nome(local, nome), local


def test_cidade_e_lida_do_endereco_do_faker():
    assert cidade_do_endereco(
        "Jardim Campos, 87, Vila Da Luz, 31706-690 da Mata de Silveira / SE"
    ) == "da Mata de Silveira"
    assert cidade_do_endereco("Largo Alves, 1, Vila Da Ária, 63608377 Ferreira / ES") == (
        "Ferreira"
    )


def test_endereco_fora_do_formato_nao_tem_cidade():
    assert cidade_do_endereco("Rua sem CEP") is None
