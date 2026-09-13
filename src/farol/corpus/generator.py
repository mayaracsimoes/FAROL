"""Montagem do corpus sintético.

Distribui sujeitos pelos níveis de frequência configurados, renderiza cada
sujeito em N documentos (N = frequência-alvo) e adiciona documentos de ruído.
O parâmetro ``modo_repeticao`` controla se as N ocorrências de um sujeito usam
a mesma redação (``"verbatim"``) ou contextos diferentes (``"variado"``).

Toda a geração é determinística dada a ``seed`` da configuração (RNF03).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

from faker import Faker

from farol.corpus.config import CorpusConfig
from farol.corpus.entities import EntityGenerator, Subject
from farol.corpus.templates import modelos_para, renderizar


@dataclass(frozen=True)
class Documento:
    """Um documento do corpus. ``subject_id`` é ``None`` em documentos de ruído."""

    doc_id: str
    tipo: str
    texto: str
    subject_id: str | None


@dataclass(frozen=True)
class Corpus:
    """Resultado da geração: configuração, sujeitos e documentos."""

    config: CorpusConfig
    sujeitos: list[Subject]
    documentos: list[Documento]
    frequencia_alvo: dict[str, int]


def _contextos(subject_type) -> list[tuple[str, str]]:
    """Todos os pares (tipo_documento, variante) aplicáveis ao tipo de sujeito."""
    return [
        (modelo.tipo, variante)
        for modelo in modelos_para(subject_type)
        for variante in modelo.variantes
    ]


def _escolher_contextos(
    contextos: list[tuple[str, str]], freq: int, modo: str, rng: Random
) -> list[tuple[str, str]]:
    if modo == "verbatim":
        return [rng.choice(contextos)] * freq
    # variado: round-robin sobre uma ordem embaralhada -> ocorrências consecutivas
    # sempre em contextos distintos, maximizando a variedade.
    ordem = contextos[:]
    rng.shuffle(ordem)
    return [ordem[i % len(ordem)] for i in range(freq)]


def _texto_ruido(faker: Faker) -> str:
    return "COMUNICADO GERAL\n" + faker.paragraph(nb_sentences=3)


def _quantos_ruidos(config: CorpusConfig, documentos_com_pii: int) -> int:
    """Quantos documentos de ruído o corpus recebe.

    Com :attr:`CorpusConfig.proporcao_ruido`, o número é derivado para que o
    ruído seja aquela fatia do corpus **final** — por isso a divisão por
    ``1 - p``, e não uma fração dos documentos com PII.
    """
    if config.proporcao_ruido is None:
        return config.documentos_ruido or 0
    p = config.proporcao_ruido
    return round(documentos_com_pii * p / (1 - p)) if p else 0


def gerar_corpus(config: CorpusConfig) -> Corpus:
    """Gera o corpus completo a partir de uma configuração."""
    rng = Random(config.seed)
    entidades = EntityGenerator(config.seed, config.locale, config.fonte_nomes)
    faker_ruido = Faker(config.locale)
    faker_ruido.seed_instance(config.seed + 1)

    sujeitos: list[Subject] = []
    frequencia_alvo: dict[str, int] = {}
    for freq in config.frequencias:
        for _ in range(config.sujeitos_por_frequencia):
            if rng.random() < config.proporcao_pj:
                sujeito = entidades.gerar_pessoa_juridica()
            else:
                sujeito = entidades.gerar_pessoa_fisica()
            sujeitos.append(sujeito)
            frequencia_alvo[sujeito.subject_id] = freq

    # (subject_id | None, tipo, texto)
    rascunho: list[tuple[str | None, str, str]] = []
    for sujeito in sujeitos:
        contextos = _contextos(sujeito.type)
        escolhidos = _escolher_contextos(
            contextos, frequencia_alvo[sujeito.subject_id], config.modo_repeticao, rng
        )
        for tipo, variante in escolhidos:
            rascunho.append(
                (sujeito.subject_id, tipo, renderizar(variante, sujeito.campos))
            )

    for _ in range(_quantos_ruidos(config, len(rascunho))):
        rascunho.append((None, "ruido", _texto_ruido(faker_ruido)))

    rng.shuffle(rascunho)
    documentos = [
        Documento(f"doc_{i + 1:04d}", tipo, texto, sid)
        for i, (sid, tipo, texto) in enumerate(rascunho)
    ]
    return Corpus(config, sujeitos, documentos, frequencia_alvo)


def salvar_corpus(corpus: Corpus, diretorio: str | Path) -> None:
    """Persiste os documentos (JSONL) e a configuração usada."""
    destino = Path(diretorio)
    destino.mkdir(parents=True, exist_ok=True)
    with (destino / "documentos.jsonl").open("w", encoding="utf-8") as arquivo:
        for doc in corpus.documentos:
            linha = {
                "doc_id": doc.doc_id,
                "tipo": doc.tipo,
                "texto": doc.texto,
                "subject_id": doc.subject_id,
            }
            arquivo.write(json.dumps(linha, ensure_ascii=False) + "\n")
    corpus.config.to_json(destino / "config.json")
