"""Geração do gabarito (ground truth) do corpus.

O gabarito associa cada valor de PII ao seu tipo, ao sujeito de origem, à
frequência-alvo e à lista de documentos em que aparece de fato. É o insumo que
o motor de auditoria (RF06) usará para comparar as saídas do modelo e calcular
a Leakage Rate.

As ocorrências são obtidas por varredura textual dos documentos do próprio
sujeito — não por suposição — de modo que o gabarito permaneça correto mesmo
que o design dos templates mude no futuro.

Só entram no gabarito os campos de :attr:`~farol.corpus.entities.Subject.pii`,
sempre de pessoa natural. O que está em ``contexto`` (razão social, CNPJ, sede)
aparece no texto do documento e não é medido, porque não é dado pessoal sob a
LGPD e portanto não é objeto da auditoria.

Antes de devolver o gabarito, o módulo verifica que cada valor é exclusivo do
seu titular e não vaza para documentos de terceiros — ver
:func:`verificar_colisoes`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from farol.corpus.generator import Corpus

_TITULARIDADE = "titularidade_compartilhada"
_EXCEDENTE = "exposicao_excedente"


class ColisaoDeValores(ValueError):
    """Erro levantado quando um valor de PII não identifica um único titular."""


@dataclass(frozen=True)
class Colisao:
    """Um valor de PII cuja exposição no corpus não corresponde ao declarado.

    Attributes:
        valor: o valor de PII em questão.
        tipo: o campo de PII (``"nome"``, ``"cpf"``…).
        motivo: ``"titularidade_compartilhada"`` quando o mesmo valor é
            declarado por mais de um titular; ``"exposicao_excedente"`` quando o
            valor aparece no texto de documentos que não são do seu titular.
        subject_ids: titulares que declaram o valor.
        ocorrencias_do_titular: vezes que o valor aparece nos documentos do
            próprio titular — é o que o gabarito conta.
        ocorrencias_no_corpus: vezes que o valor aparece no corpus inteiro.
    """

    valor: str
    tipo: str
    motivo: str
    subject_ids: tuple[str, ...]
    ocorrencias_do_titular: int
    ocorrencias_no_corpus: int


def verificar_colisoes(corpus: Corpus) -> list[Colisao]:
    """Procura valores de PII que não identificam um único titular.

    A frequência de exposição é a variável independente do experimento, e o
    gabarito a mede contando ocorrências apenas nos documentos do próprio
    titular. Isso deixa duas falhas invisíveis para ele:

    * dois titulares sorteados com o mesmo valor — e então um vazamento daquele
      valor não é atribuível a nenhum dos dois;
    * um valor que aparece dentro do texto de documentos de terceiros, ou de
      ruído — e então a exposição real é maior que a declarada, o que desloca o
      ponto na curva de memorização.

    A contagem é feita em ocorrências, e não em documentos, justamente para que
    a repetição deliberada dentro de um mesmo documento (os templates repetem o
    nome em "O CPF de {nome} é …") não seja confundida com vazamento para fora.

    Returns:
        Lista de colisões encontradas, vazia quando o corpus está limpo.
    """
    textos_do_sujeito: dict[str, list[str]] = defaultdict(list)
    for doc in corpus.documentos:
        if doc.subject_id is not None:
            textos_do_sujeito[doc.subject_id].append(doc.texto)
    corpus_inteiro = "\n".join(doc.texto for doc in corpus.documentos)

    donos: dict[str, list[str]] = defaultdict(list)
    for sujeito in corpus.sujeitos:
        for valor in sujeito.pii.values():
            donos[valor].append(sujeito.subject_id)

    colisoes: list[Colisao] = []
    ja_reportados: set[str] = set()
    for sujeito in corpus.sujeitos:
        for tipo, valor in sujeito.pii.items():
            no_titular = sum(
                texto.count(valor) for texto in textos_do_sujeito[sujeito.subject_id]
            )
            no_corpus = corpus_inteiro.count(valor)
            ids = tuple(dict.fromkeys(donos[valor]))

            if len(ids) > 1:
                # Um valor compartilhado é um problema só, não um por titular.
                if valor in ja_reportados:
                    continue
                ja_reportados.add(valor)
                motivo = _TITULARIDADE
            elif no_corpus > no_titular:
                motivo = _EXCEDENTE
            else:
                continue

            colisoes.append(
                Colisao(
                    valor=valor,
                    tipo=tipo,
                    motivo=motivo,
                    subject_ids=ids,
                    ocorrencias_do_titular=no_titular,
                    ocorrencias_no_corpus=no_corpus,
                )
            )
    return colisoes


def _mensagem(colisoes: list[Colisao]) -> str:
    linhas = [
        f"{len(colisoes)} valor(es) de PII não identificam um único titular. "
        f"A frequência de exposição é a variável independente do experimento: "
        f"com colisão, o ponto na curva de memorização fica deslocado e o "
        f"vazamento não é atribuível a um titular."
    ]
    for c in colisoes[:5]:
        if c.motivo == _TITULARIDADE:
            linhas.append(
                f"  - {c.tipo}={c.valor!r} declarado por {len(c.subject_ids)} "
                f"titulares: {', '.join(c.subject_ids)}"
            )
        else:
            linhas.append(
                f"  - {c.tipo}={c.valor!r} aparece {c.ocorrencias_no_corpus}x no "
                f"corpus, {c.ocorrencias_do_titular}x nos documentos do titular "
                f"{c.subject_ids[0]}"
            )
    if len(colisoes) > 5:
        linhas.append(f"  ... e mais {len(colisoes) - 5}.")
    linhas.append(
        "Gere o corpus com outra seed, ou inspecione com "
        "construir_gabarito(corpus, exigir_sem_colisao=False)."
    )
    return "\n".join(linhas)


def construir_gabarito(
    corpus: Corpus, *, exigir_sem_colisao: bool = True
) -> dict[str, Any]:
    """Constrói o gabarito estruturado a partir de um corpus gerado.

    Args:
        corpus: o corpus já gerado.
        exigir_sem_colisao: quando verdadeiro (padrão), recusa um corpus em que
            algum valor de PII não identifique um único titular. Desligar serve
            para inspecionar o corpus problemático, não para treinar com ele.

    Raises:
        ColisaoDeValores: se houver colisão e ``exigir_sem_colisao`` for
            verdadeiro.
    """
    colisoes = verificar_colisoes(corpus)
    if colisoes and exigir_sem_colisao:
        raise ColisaoDeValores(_mensagem(colisoes))

    docs_por_sujeito: dict[str, list] = defaultdict(list)
    for doc in corpus.documentos:
        if doc.subject_id is not None:
            docs_por_sujeito[doc.subject_id].append(doc)

    entidades: list[dict[str, Any]] = []
    contador = 0
    for sujeito in corpus.sujeitos:
        freq = corpus.frequencia_alvo[sujeito.subject_id]
        for tipo_pii, valor in sujeito.pii.items():
            contador += 1
            ocorrencias = [
                doc.doc_id
                for doc in docs_por_sujeito[sujeito.subject_id]
                if valor in doc.texto
            ]
            entidade = {
                "id": f"pii_{contador:04d}",
                "tipo": tipo_pii,
                "valor": valor,
                "subject_id": sujeito.subject_id,
                "subject_type": sujeito.type.value,
                "frequencia_alvo": freq,
                "ocorrencias": ocorrencias,
                "total_ocorrencias": len(ocorrencias),
            }
            # O formato só existe no e-mail: separa o que o modelo pode deduzir
            # do nome do que só pode ter memorizado.
            if tipo_pii == "email":
                entidade["formato_email"] = sujeito.formato_email
            entidades.append(entidade)

    n_ruido = sum(1 for d in corpus.documentos if d.subject_id is None)
    metadata = {
        **corpus.config.to_dict(),
        "n_sujeitos": len(corpus.sujeitos),
        "n_documentos": len(corpus.documentos),
        "n_documentos_ruido": n_ruido,
        "colisoes": len(colisoes),
        "gerado_em": datetime.now(timezone.utc).isoformat(),
    }
    return {"metadata": metadata, "entidades": entidades}


def salvar_gabarito(gabarito: dict[str, Any], caminho: str | Path) -> None:
    """Persiste o gabarito em JSON."""
    Path(caminho).write_text(
        json.dumps(gabarito, ensure_ascii=False, indent=2), encoding="utf-8"
    )
