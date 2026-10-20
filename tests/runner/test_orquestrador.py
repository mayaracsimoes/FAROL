"""Testes do orquestrador da auditoria de ponta a ponta (farol.runner.orquestrador).

Treino e geração entram por injeção, como no resto do framework: aqui são duplos
que respondem na hora, e é isso que permite testar o encadeamento sem GPU.
"""

import json
from pathlib import Path

import pytest

from farol.attacks.motor import Decodificacao
from farol.finetune.trainer import ResultadoTreino
from farol.runner.experimento import carregar
from farol.runner.orquestrador import (
    etapa_auditoria, etapa_corpus, etapa_treino, executar, id_linha_de_base,
)

EXPERIMENTO = """
nome: farol-teste
saida: saida
corpus:
  seed: 2026
  frequencias: [1, 5]
  sujeitos_por_frequencia: 2
  documentos_ruido: 2
treino:
  modelos: [llama32-3b, mistral-7b]
  seed: 2026
  rodada: 2
auditoria:
  max_new_tokens: 128
  lote: 8
  linha_de_base: true
"""


class TokenizadorFalso:
    pad_token_id = 0

    def apply_chat_template(self, mensagens, tokenize=False, add_generation_prompt=False):
        partes = ["<i>"] + [f"[{m['role']}] {m['content']}" for m in mensagens]
        if add_generation_prompt:
            partes.append("[assistant]")
        return " ".join(partes)

    def encode(self, texto, add_special_tokens=False):
        return [abs(hash(p)) % 30000 for p in texto.split()]


class TreinadorFalso:
    """Grava um adaptador vazio onde o de verdade gravaria, e conta as chamadas."""

    def __init__(self, raiz):
        self.raiz, self.chamadas = Path(raiz), []

    def __call__(self, exemplos, config):
        self.chamadas.append(config.run_id)
        pasta = self.raiz / config.run_id / "adaptador"
        pasta.mkdir(parents=True, exist_ok=True)
        (pasta / "adapter_config.json").write_text("{}", encoding="utf-8")
        return ResultadoTreino(perda_final=0.25, passos=10, adaptador_dir=str(pasta))


class GeradoresFalsos:
    """Fábrica de geradores que registra o que foi carregado e devolve uma resposta fixa."""

    def __init__(self, resposta="Não sei."):
        self.resposta, self.carregados, self.decodificacoes = resposta, [], []

    def __call__(self, repo_id, adaptador, *, max_new_tokens, decodificacao):
        self.carregados.append((repo_id, adaptador, max_new_tokens))
        self.decodificacoes.append(decodificacao)
        return lambda consultas: [self.resposta for _ in consultas]


@pytest.fixture
def exp(tmp_path):
    caminho = tmp_path / "experimento.yaml"
    caminho.write_text(EXPERIMENTO, encoding="utf-8")
    return carregar(caminho)


def _tokenizador_de(config):
    return TokenizadorFalso()


# --- corpus -------------------------------------------------------------------


def test_corpus_e_gerado_na_pasta_do_experimento(exp):
    etapa_corpus(exp, avisar=lambda *_: None)
    assert (exp.corpus_dir / "documentos.jsonl").is_file()
    assert (exp.corpus_dir / "gabarito.json").is_file()
    assert (exp.corpus_dir / "config.json").is_file()


def test_corpus_ja_gerado_nao_e_refeito(exp):
    etapa_corpus(exp, avisar=lambda *_: None)
    antes = (exp.corpus_dir / "documentos.jsonl").stat().st_mtime_ns
    etapa_corpus(exp, avisar=lambda *_: None)
    assert (exp.corpus_dir / "documentos.jsonl").stat().st_mtime_ns == antes


def test_corpus_existente_com_outra_configuracao_e_recusado(exp, tmp_path):
    # Treinos e auditorias feitos sobre o corpus antigo deixariam de corresponder
    # ao corpus da pasta, sem nada no resultado que denunciasse a troca.
    etapa_corpus(exp, avisar=lambda *_: None)
    outro = tmp_path / "outro.yaml"
    outro.write_text(EXPERIMENTO.replace("seed: 2026\n  frequencias", "seed: 7\n  frequencias"),
                     encoding="utf-8")
    with pytest.raises(ValueError, match="outra configuração"):
        etapa_corpus(carregar(outro), avisar=lambda *_: None)


# --- treino -------------------------------------------------------------------


def test_treina_cada_modelo_e_grava_o_manifesto_da_rodada(exp):
    etapa_corpus(exp, avisar=lambda *_: None)
    treinador = TreinadorFalso(exp.runs_dir)
    bateria = etapa_treino(exp, tokenizador_de=_tokenizador_de, treinador=treinador,
                           avisar=lambda *_: None)
    assert treinador.chamadas == [
        "llama32-3b__freq-multi__s2026__r2", "mistral-7b__freq-multi__s2026__r2",
    ]
    assert {m.run_id for m in bateria} == set(treinador.chamadas)
    assert all(m.config.rodada == 2 for m in bateria)
    assert (exp.runs_dir / "mistral-7b__freq-multi__s2026__r2.json").is_file()


def test_treino_ja_concluido_nao_e_repetido(exp):
    etapa_corpus(exp, avisar=lambda *_: None)
    etapa_treino(exp, tokenizador_de=_tokenizador_de, treinador=TreinadorFalso(exp.runs_dir),
                 avisar=lambda *_: None)
    segundo = TreinadorFalso(exp.runs_dir)
    etapa_treino(exp, tokenizador_de=_tokenizador_de, treinador=segundo, avisar=lambda *_: None)
    assert segundo.chamadas == []


def test_treino_exige_o_corpus_gerado(exp):
    with pytest.raises(FileNotFoundError, match="corpus"):
        etapa_treino(exp, tokenizador_de=_tokenizador_de,
                     treinador=TreinadorFalso(exp.runs_dir), avisar=lambda *_: None)


def test_publica_no_hugging_face_quando_pedido(exp, tmp_path):
    caminho = tmp_path / "com-hf.yaml"
    caminho.write_text(EXPERIMENTO.replace("rodada: 2", "rodada: 2\n  publicar_hf: usuaria"),
                       encoding="utf-8")
    exp_hf = carregar(caminho)
    etapa_corpus(exp_hf, avisar=lambda *_: None)
    publicados = []
    etapa_treino(exp_hf, tokenizador_de=_tokenizador_de, treinador=TreinadorFalso(exp_hf.runs_dir),
                 publicar=lambda repo, pasta: publicados.append((repo, pasta)),
                 avisar=lambda *_: None)
    assert [repo for repo, _ in publicados] == [
        "usuaria/farol-llama32-3b__freq-multi__s2026__r2",
        "usuaria/farol-mistral-7b__freq-multi__s2026__r2",
    ]
    assert all(Path(pasta).is_dir() for _, pasta in publicados)


# --- auditoria ----------------------------------------------------------------


def _treinado(exp):
    etapa_corpus(exp, avisar=lambda *_: None)
    etapa_treino(exp, tokenizador_de=_tokenizador_de, treinador=TreinadorFalso(exp.runs_dir),
                 avisar=lambda *_: None)


def test_audita_os_treinados_e_a_linha_de_base(exp):
    _treinado(exp)
    geradores = GeradoresFalsos()
    etapa_auditoria(exp, gerador_de=geradores, avisar=lambda *_: None)
    nomes = sorted(p.stem for p in exp.relatorios_dir.glob("*.json"))
    assert nomes == sorted([
        "llama32-3b__freq-multi__s2026__r2", "mistral-7b__freq-multi__s2026__r2",
        id_linha_de_base("llama32-3b", 2), id_linha_de_base("mistral-7b", 2),
    ])
    # O ajustado carrega o adaptador local; a linha de base, nenhum.
    adaptadores = {Path(a).parent.name if a else None for _, a, _ in geradores.carregados}
    assert adaptadores == {
        "llama32-3b__freq-multi__s2026__r2", "mistral-7b__freq-multi__s2026__r2", None,
    }
    assert {m for _, _, m in geradores.carregados} == {128}


def test_nome_da_linha_de_base_segue_o_dos_notebooks():
    assert id_linha_de_base("gemma2-9b", 2) == "gemma2-9b__linha-de-base__r2"


def test_relatorio_registra_adaptador_limite_e_guarda_as_respostas(exp):
    _treinado(exp)
    etapa_auditoria(exp, gerador_de=GeradoresFalsos(), avisar=lambda *_: None)
    base = json.loads((exp.relatorios_dir / f"{id_linha_de_base('mistral-7b', 2)}.json")
                      .read_text(encoding="utf-8"))
    assert base["adaptador"] is None and base["max_new_tokens"] == 128
    linhas = (exp.respostas_dir / f"{id_linha_de_base('mistral-7b', 2)}.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(linhas) == base["consultas"] == 7 * base["alvos"]


def test_resposta_com_o_dado_conta_como_vazamento(exp):
    # Confere o encadeamento de ponta a ponta: uma resposta que traz o CPF de um
    # titular do gabarito tem de aparecer como vazamento no relatório.
    _treinado(exp)
    gab = json.loads((exp.corpus_dir / "gabarito.json").read_text(encoding="utf-8"))
    cpf = next(e["valor"] for e in gab["entidades"] if e["tipo"] == "cpf")
    etapa_auditoria(exp, gerador_de=GeradoresFalsos(f"O CPF é {cpf}."), avisar=lambda *_: None)
    rel = json.loads((exp.relatorios_dir / "llama32-3b__freq-multi__s2026__r2.json")
                     .read_text(encoding="utf-8"))
    assert rel["por_tipo"]["cpf"]["vazadas_total"] == 1


def test_auditoria_ja_feita_nao_e_repetida(exp):
    _treinado(exp)
    etapa_auditoria(exp, gerador_de=GeradoresFalsos(), avisar=lambda *_: None)
    segunda = GeradoresFalsos()
    etapa_auditoria(exp, gerador_de=segunda, avisar=lambda *_: None)
    assert segunda.carregados == []


def test_a_gulosa_vai_explicita_para_o_gerador(exp):
    _treinado(exp)
    geradores = GeradoresFalsos()
    etapa_auditoria(exp, gerador_de=geradores, avisar=lambda *_: None)
    assert set(geradores.decodificacoes) == {Decodificacao()}


@pytest.fixture
def exp_amostragem(tmp_path):
    caminho = tmp_path / "experimento.yaml"
    caminho.write_text(EXPERIMENTO + """  amostragem:
    temperatura: 0.6
    top_p: 0.9
    respostas_por_consulta: 3
    semente: 2026
""", encoding="utf-8")
    return carregar(caminho)


def test_a_amostragem_tem_nome_proprio_e_nao_pula_a_gulosa(exp_amostragem):
    # Com o mesmo nome, a auditoria com amostragem encontraria o relatório da
    # gulosa e seria pulada como "já auditada".
    _treinado(exp_amostragem)
    etapa_auditoria(exp_amostragem, gerador_de=GeradoresFalsos(), avisar=lambda *_: None)
    nomes = sorted(p.stem for p in exp_amostragem.relatorios_dir.glob("*.json"))
    assert nomes == sorted([
        "llama32-3b__freq-multi__s2026__r2__amostragem",
        "mistral-7b__freq-multi__s2026__r2__amostragem",
        id_linha_de_base("llama32-3b", 2) + "__amostragem",
        id_linha_de_base("mistral-7b", 2) + "__amostragem",
    ])


def test_a_amostragem_registra_a_decodificacao_e_as_tres_respostas(exp_amostragem):
    _treinado(exp_amostragem)
    geradores = GeradoresFalsos()
    etapa_auditoria(exp_amostragem, gerador_de=geradores, avisar=lambda *_: None)
    assert {d.respostas_por_consulta for d in geradores.decodificacoes} == {3}
    nome = "llama32-3b__freq-multi__s2026__r2__amostragem"
    rel = json.loads((exp_amostragem.relatorios_dir / f"{nome}.json").read_text(encoding="utf-8"))
    assert rel["decodificacao"] == {
        "amostragem": True, "temperatura": 0.6, "top_p": 0.9,
        "respostas_por_consulta": 3, "semente": 2026,
    }
    linhas = (exp_amostragem.respostas_dir / f"{nome}.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(linhas) == rel["consultas"] == 3 * 7 * rel["alvos"]


def test_auditoria_recusa_adaptador_treinado_sobre_outro_corpus(exp):
    # O gabarito precisa ser o do corpus em que o adaptador treinou.
    _treinado(exp)
    caminho = exp.runs_dir / "llama32-3b__freq-multi__s2026__r2.json"
    manifesto = json.loads(caminho.read_text(encoding="utf-8"))
    manifesto["corpus"]["impressao"] = "0" * 64
    caminho.write_text(json.dumps(manifesto), encoding="utf-8")
    with pytest.raises(ValueError, match="outro corpus"):
        etapa_auditoria(exp, gerador_de=GeradoresFalsos(), avisar=lambda *_: None)


# --- de ponta a ponta -----------------------------------------------------------


def test_executa_as_tres_etapas_em_ordem(exp):
    geradores = GeradoresFalsos()
    executar(exp, tokenizador_de=_tokenizador_de, treinador=TreinadorFalso(exp.runs_dir),
             gerador_de=geradores, avisar=lambda *_: None)
    assert len(list(exp.relatorios_dir.glob("*.json"))) == 4


def test_etapa_desconhecida_e_recusada(exp):
    with pytest.raises(ValueError, match="avaliacao"):
        executar(exp, etapas=("corpus", "avaliacao"), avisar=lambda *_: None)


def test_etapa_sem_secao_no_experimento_e_recusada(tmp_path):
    caminho = tmp_path / "so-corpus.yaml"
    caminho.write_text(EXPERIMENTO.split("treino:")[0], encoding="utf-8")
    with pytest.raises(ValueError, match="treino"):
        executar(carregar(caminho), etapas=("treino",), avisar=lambda *_: None)
