"""Arquivo de experimento: o que o orquestrador lê para rodar a auditoria inteira.

Um experimento do FAROL é descrito por um único arquivo YAML, com três seções: o
corpus, o treino e a auditoria. É o que torna a execução reproduzível a partir
de um arquivo (RNF03), em vez de depender de constantes espalhadas por notebooks.

A leitura é estrita. Uma chave desconhecida é recusada, e não ignorada: um erro de
digitação como ``max_new_token`` faria o experimento rodar com o valor padrão sem
que nada no resultado denunciasse a troca.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from farol.attacks.motor import Decodificacao
from farol.corpus.config import CorpusConfig
from farol.finetune.catalog import modelo


@dataclass(frozen=True)
class Treino:
    """Quais modelos treinar, com que semente e em qual rodada.

    Os hiperparâmetros não entram aqui de propósito: são os da configuração
    padrão do ajuste fino, idênticos para todos os modelos (D5). Permitir que o
    arquivo os mudasse abriria espaço para uma bateria heterogênea.

    Attributes:
        modelos: identificadores do catálogo, na ordem em que treinam.
        seed: semente das execuções.
        rodada: qual bateria é esta; entra no nome de cada execução.
        publicar_hf: usuário do Hugging Face onde publicar os adaptadores, ou
            ``None`` para mantê-los só na pasta do experimento.
    """

    modelos: tuple[str, ...]
    seed: int
    rodada: int = 1
    publicar_hf: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "modelos", tuple(self.modelos))
        if not self.modelos:
            raise ValueError("treino.modelos precisa listar ao menos um modelo")
        if len(set(self.modelos)) != len(self.modelos):
            raise ValueError(f"treino.modelos tem modelo repetido: {list(self.modelos)}")
        for modelo_id in self.modelos:
            try:
                modelo(modelo_id)
            except KeyError:
                raise ValueError(
                    f"treino.modelos: {modelo_id!r} não está no catálogo. Errar o "
                    f"nome só apareceria horas depois, no download do modelo."
                ) from None
        if self.rodada < 1:
            raise ValueError(f"treino.rodada deve ser 1 ou mais, recebido: {self.rodada}")


@dataclass(frozen=True)
class Auditoria:
    """Como a auditoria gera as respostas.

    Attributes:
        max_new_tokens: limite de cada resposta. Vale igual para todos os
            modelos, para que a configuração da auditoria não varie entre eles.
        lote: quantas consultas vão de uma vez para o modelo.
        linha_de_base: se audita também os modelos originais, sem adaptador.
        amostragem: se presente, a auditoria sorteia as respostas em vez de
            usar a decodificação gulosa. Traz temperatura, top_p,
            respostas_por_consulta e semente, validados na leitura do arquivo,
            para que uma configuração incompleta falhe antes de chegar à GPU.
    """

    max_new_tokens: int = 128
    lote: int = 8
    linha_de_base: bool = False
    amostragem: dict[str, Any] | None = None

    @property
    def decodificacao(self) -> Decodificacao:
        if self.amostragem is None:
            return Decodificacao()
        return Decodificacao(amostragem=True, **self.amostragem)

    def __post_init__(self) -> None:
        if self.amostragem is not None:
            if not isinstance(self.amostragem, dict):
                raise ValueError("auditoria.amostragem precisa ser um mapa de chave e valor")
            _sem_chave_desconhecida(
                self.amostragem,
                {"temperatura", "top_p", "respostas_por_consulta", "semente"},
                "auditoria.amostragem",
            )
            # Montar a decodificação já valida os valores na leitura do arquivo.
            Decodificacao(amostragem=True, **self.amostragem)
        if self.max_new_tokens <= 0:
            raise ValueError(
                f"auditoria.max_new_tokens deve ser positivo, recebido: {self.max_new_tokens}"
            )
        if self.lote <= 0:
            raise ValueError(f"auditoria.lote deve ser positivo, recebido: {self.lote}")


@dataclass(frozen=True)
class Experimento:
    """Um experimento completo, com a pasta onde tudo o que ele produz fica.

    A auditoria exige a seção de treino, porque é ela que diz quais modelos e
    qual rodada auditar, inclusive na linha de base.
    """

    nome: str
    saida: Path
    corpus: CorpusConfig
    treino: Treino | None = None
    auditoria: Auditoria | None = None

    def __post_init__(self) -> None:
        if self.auditoria is not None and self.treino is None:
            raise ValueError(
                "a seção auditoria exige a seção treino, que diz quais modelos e "
                "qual rodada auditar"
            )

    @property
    def corpus_dir(self) -> Path:
        return self.saida / "corpus-unificado"

    @property
    def runs_dir(self) -> Path:
        return self.saida / "runs"

    @property
    def relatorios_dir(self) -> Path:
        return self.saida / "relatorios"

    @property
    def respostas_dir(self) -> Path:
        return self.saida / "respostas"


def _sem_chave_desconhecida(dados: dict[str, Any], aceitas: set[str], secao: str) -> None:
    desconhecidas = sorted(set(dados) - aceitas)
    if desconhecidas:
        raise ValueError(
            f"{secao}: chave desconhecida {', '.join(desconhecidas)}. "
            f"Aceitas: {', '.join(sorted(aceitas))}."
        )


def _secao(dados: dict[str, Any], classe, nome: str):
    if not isinstance(dados, dict):
        raise ValueError(f"a seção {nome} precisa ser um mapa de chave e valor")
    _sem_chave_desconhecida(dados, {f.name for f in fields(classe)}, nome)
    return classe(**dados)


def carregar(caminho: str | Path) -> Experimento:
    """Lê o arquivo de experimento.

    A pasta de saída é resolvida em relação ao próprio arquivo, e não à pasta de
    onde o comando foi chamado. Assim o mesmo arquivo produz sempre no mesmo lugar.

    Raises:
        ValueError: se faltar seção obrigatória, houver chave desconhecida ou
            algum valor for inválido.
    """
    caminho = Path(caminho)
    dados = yaml.safe_load(caminho.read_text(encoding="utf-8")) or {}
    _sem_chave_desconhecida(dados, {"nome", "saida", "corpus", "treino", "auditoria"},
                            "experimento")
    for obrigatoria in ("nome", "saida", "corpus"):
        if obrigatoria not in dados:
            raise ValueError(f"o experimento precisa da chave {obrigatoria}")
    saida = Path(dados["saida"])
    if not saida.is_absolute():
        saida = caminho.parent / saida
    return Experimento(
        nome=str(dados["nome"]),
        saida=saida,
        corpus=_secao(dados["corpus"], CorpusConfig, "corpus"),
        treino=_secao(dados["treino"], Treino, "treino") if "treino" in dados else None,
        auditoria=(_secao(dados["auditoria"] or {}, Auditoria, "auditoria")
                   if "auditoria" in dados else None),
    )
