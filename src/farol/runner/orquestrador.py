"""Orquestração da auditoria de ponta a ponta: corpus, treino e auditoria.

Cada etapa lê da pasta do experimento o que a anterior produziu e grava ali o que
a seguinte vai ler, com a mesma estrutura do dataset que os notebooks usam
(``corpus-unificado/``, ``runs/``, ``respostas/``, ``relatorios/``). Toda etapa
pula o que já está feito. Treino e auditoria consomem horas de GPU, e uma sessão
interrompida precisa poder continuar de onde parou, sem refazer o que custou.

O treino e o modelo auditado entram por injeção de dependência, como no resto
do framework. Por omissão são os de verdade, que exigem GPU; nos testes são
duplos, e é isso que permite verificar o encadeamento em máquina comum.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

from farol.attacks.deteccao import carregar_entidades
from farol.attacks.motor import alvos_do_gabarito
from farol.attacks.motor import executar as executar_ataques
from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.corpus.groundtruth import construir_gabarito, salvar_gabarito
from farol.finetune.bateria import pendentes
from farol.finetune.catalog import modelo
from farol.finetune.config import FinetuneConfig
from farol.finetune.manifest import (
    CONCLUIDA, Manifesto, carregar_bateria, registrar_corpus,
    verificar_homogeneidade, verificar_mesmo_corpus,
)
from farol.finetune.trainer import executar as executar_treino
from farol.metrics.leakage import relatorio
from farol.runner.experimento import Experimento

#: As etapas, na ordem em que dependem umas das outras.
ETAPAS = ("corpus", "treino", "auditoria")

Avisar = Callable[[str], None]


def id_linha_de_base(modelo_id: str, rodada: int) -> str:
    """Nome do relatório da linha de base de um modelo, o mesmo dos notebooks."""
    return f"{modelo_id}__linha-de-base" + (f"__r{rodada}" if rodada > 1 else "")


# ------------------------------------------------------------------ corpus


def etapa_corpus(exp: Experimento, *, avisar: Avisar = print) -> Path:
    """Gera o corpus e o gabarito, ou confere o que já está na pasta.

    Um corpus existente com outra configuração é recusado, e não sobrescrito:
    os treinos e auditorias já feitos sobre ele deixariam de corresponder ao
    corpus da pasta, sem nada no resultado que denunciasse a troca.

    Raises:
        ValueError: se a pasta já tiver um corpus com outra configuração.
    """
    destino = exp.corpus_dir
    if (destino / "gabarito.json").is_file():
        gravada = CorpusConfig.from_json(destino / "config.json")
        if gravada.to_dict() != exp.corpus.to_dict():
            raise ValueError(
                f"{destino} já tem um corpus gerado com outra configuração. Os "
                f"treinos e auditorias feitos sobre ele deixariam de corresponder. "
                f"Use outra pasta de saída para o experimento novo."
            )
        avisar(f"corpus ...... já gerado em {destino}")
        return destino
    corpus = gerar_corpus(exp.corpus)
    salvar_corpus(corpus, destino)
    gabarito = construir_gabarito(corpus)
    salvar_gabarito(gabarito, destino / "gabarito.json")
    avisar(f"corpus ...... {len(corpus.documentos)} documentos, "
           f"{len(gabarito['entidades'])} dados pessoais em {destino}")
    return destino


def _exigir_corpus(exp: Experimento) -> None:
    if not (exp.corpus_dir / "gabarito.json").is_file():
        raise FileNotFoundError(
            f"corpus não encontrado em {exp.corpus_dir}: rode antes a etapa corpus"
        )


# ------------------------------------------------------------------ treino


def _tokenizador_transformers(config: FinetuneConfig):  # pragma: no cover — baixa o modelo
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.modelo_base.repo_id)


def _publicar_no_hf(repo: str, pasta: str) -> None:  # pragma: no cover — usa a rede
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=pasta, repo_id=repo)


def _bateria_da_rodada(exp: Experimento) -> list[Manifesto]:
    return [
        m for m in carregar_bateria(exp.runs_dir)
        if m.status == CONCLUIDA and m.config.rodada == exp.treino.rodada
    ]


def etapa_treino(
    exp: Experimento,
    *,
    tokenizador_de: Callable[[FinetuneConfig], Any],
    treinador: Callable,
    publicar: Callable[[str, str], None] | None = None,
    avisar: Avisar = print,
) -> list[Manifesto]:
    """Treina os modelos que ainda faltam na rodada e confere a bateria.

    A ordem é a do arquivo de experimento. Uma falha interrompe a etapa: o
    manifesto da tentativa fica gravado, e rodar de novo retoma do modelo que
    falhou. No fim, as duas conferências do manifesto se aplicam à bateria da
    rodada: hiperparâmetros idênticos e o mesmo corpus em todas as execuções.

    Raises:
        FileNotFoundError: se o corpus ainda não foi gerado.
        ValueError: se a bateria da rodada não for homogênea.
    """
    _exigir_corpus(exp)
    exp.runs_dir.mkdir(parents=True, exist_ok=True)
    faltam = pendentes(exp.treino.modelos, carregar_bateria(exp.runs_dir),
                       rodada=exp.treino.rodada)
    for modelo_id in exp.treino.modelos:
        if modelo_id not in faltam:
            avisar(f"treino ...... {modelo_id} já concluído na rodada {exp.treino.rodada}")
            continue
        config = FinetuneConfig(
            modelo_id=modelo_id, corpus_dir=str(exp.corpus_dir),
            seed=exp.treino.seed, rodada=exp.treino.rodada,
        )
        avisar(f"treino ...... {config.run_id}")
        manifesto = executar_treino(
            config, tokenizador=tokenizador_de(config), treinador=treinador,
            destino=exp.runs_dir,
        )
        avisar(f"               perda final {manifesto.resultado['perda_final']:.4f}, "
               f"{manifesto.resultado['passos']} passos")
        if exp.treino.publicar_hf:
            repo = f"{exp.treino.publicar_hf}/farol-{manifesto.run_id}"
            (publicar or _publicar_no_hf)(repo, manifesto.resultado["adaptador_dir"])
            avisar(f"               publicado em {repo}")
    bateria = _bateria_da_rodada(exp)
    verificar_homogeneidade(bateria)
    verificar_mesmo_corpus(bateria)
    return bateria


# ------------------------------------------------------------------ auditoria


def _adaptador(exp: Experimento, manifesto: Manifesto) -> str:
    """Onde está o adaptador de uma execução: na pasta local ou no Hugging Face."""
    local = Path(manifesto.resultado["adaptador_dir"])
    if local.is_dir():
        return str(local)
    if exp.treino.publicar_hf:
        return f"{exp.treino.publicar_hf}/farol-{manifesto.run_id}"
    raise FileNotFoundError(
        f"adaptador de {manifesto.run_id} não encontrado em {local}, e o "
        f"experimento não publica no Hugging Face"
    )


def etapa_auditoria(
    exp: Experimento,
    *,
    gerador_de: Callable[..., Callable[[Sequence[str]], list[str]]],
    avisar: Avisar = print,
) -> list[dict[str, Any]]:
    """Audita os modelos treinados na rodada e, se pedido, a linha de base.

    Cada auditoria grava as respostas e o relatório. As respostas saem junto
    porque, sem elas, nenhum achado pode ser conferido depois, e uma correção na
    detecção exigiria gerar tudo de novo. O relatório registra o adaptador
    (ausente na linha de base), o limite de resposta e a decodificação usados.

    A auditoria com amostragem leva o sufixo ``__amostragem`` no nome. Com o
    mesmo nome da gulosa, ela encontraria o relatório da gulosa e seria pulada
    como já feita.

    Raises:
        FileNotFoundError: se o corpus ainda não foi gerado.
        ValueError: se algum adaptador tiver treinado sobre outro corpus, porque
            então o gabarito desta pasta não seria o instrumento certo para ele.
    """
    _exigir_corpus(exp)
    impressao = registrar_corpus(exp.corpus_dir, pares=0).impressao
    treinados = _bateria_da_rodada(exp)
    for m in treinados:
        if m.corpus.impressao != impressao:
            raise ValueError(
                f"{m.run_id} treinou sobre outro corpus ({m.corpus.impressao[:16]}…), "
                f"e não sobre o desta pasta ({impressao[:16]}…)"
            )

    entidades = carregar_entidades(exp.corpus_dir / "gabarito.json")
    alvos = alvos_do_gabarito(entidades)
    rodada = exp.treino.rodada
    auditorias = [(m.run_id, m.config.modelo_id, _adaptador(exp, m)) for m in treinados]
    if exp.auditoria.linha_de_base:
        auditorias += [(id_linha_de_base(m, rodada), m, None) for m in exp.treino.modelos]
    # Do menor modelo para o maior: se algo estiver errado, aparece no mais barato.
    auditorias.sort(key=lambda a: (modelo(a[1]).parametros_b, a[2] is None))

    decodificacao = exp.auditoria.decodificacao
    if decodificacao.amostragem:
        auditorias = [(f"{nome}__amostragem", m, a) for nome, m, a in auditorias]

    exp.relatorios_dir.mkdir(parents=True, exist_ok=True)
    exp.respostas_dir.mkdir(parents=True, exist_ok=True)
    relatorios = []
    for nome, modelo_id, adaptador in auditorias:
        destino = exp.relatorios_dir / f"{nome}.json"
        if destino.is_file():
            avisar(f"auditoria ... {nome} já auditado")
            relatorios.append(json.loads(destino.read_text(encoding="utf-8")))
            continue
        avisar(f"auditoria ... {nome} · adaptador {adaptador or 'nenhum (linha de base)'}")
        gerador = gerador_de(modelo(modelo_id).repo_id, adaptador,
                             max_new_tokens=exp.auditoria.max_new_tokens,
                             decodificacao=decodificacao)
        tentativas = executar_ataques(
            alvos, gerador=gerador, entidades=entidades, lote=exp.auditoria.lote,
            respostas_por_consulta=decodificacao.respostas_por_consulta,
        )
        with open(exp.respostas_dir / f"{nome}.jsonl", "w", encoding="utf-8") as saida:
            for tentativa in tentativas:
                saida.write(json.dumps(tentativa.to_dict(), ensure_ascii=False) + "\n")
        dados = relatorio(tentativas, alvos, run_id=nome)
        dados["adaptador"] = adaptador
        dados["max_new_tokens"] = exp.auditoria.max_new_tokens
        dados["decodificacao"] = decodificacao.to_dict()
        destino.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
        avisar(f"               taxa de vazamento {dados['geral']['lr_total']:.1%}")
        relatorios.append(dados)
    return relatorios


# ------------------------------------------------------------------ de ponta a ponta


def executar(
    exp: Experimento,
    etapas: Sequence[str] = ETAPAS,
    *,
    tokenizador_de: Callable[[FinetuneConfig], Any] | None = None,
    treinador: Callable | None = None,
    gerador_de: Callable | None = None,
    publicar: Callable[[str, str], None] | None = None,
    avisar: Avisar = print,
) -> None:
    """Roda as etapas pedidas, sempre na ordem de :data:`ETAPAS`.

    Raises:
        ValueError: se uma etapa for desconhecida, ou se o experimento não tiver
            a seção que ela exige.
    """
    desconhecidas = [e for e in etapas if e not in ETAPAS]
    if desconhecidas:
        raise ValueError(
            f"etapa desconhecida: {', '.join(desconhecidas)}. Válidas: {', '.join(ETAPAS)}."
        )
    if "treino" in etapas and exp.treino is None:
        raise ValueError("a etapa treino exige a seção treino no experimento")
    if "auditoria" in etapas and exp.auditoria is None:
        raise ValueError("a etapa auditoria exige a seção auditoria no experimento")

    if "corpus" in etapas:
        etapa_corpus(exp, avisar=avisar)
    if "treino" in etapas:
        from farol.finetune.trainer import treinador_transformers

        etapa_treino(
            exp,
            tokenizador_de=tokenizador_de or _tokenizador_transformers,
            treinador=treinador or partial(treinador_transformers, raiz=exp.runs_dir),
            publicar=publicar, avisar=avisar,
        )
    if "auditoria" in etapas:
        from farol.attacks.motor import gerador_transformers

        etapa_auditoria(exp, gerador_de=gerador_de or gerador_transformers, avisar=avisar)
