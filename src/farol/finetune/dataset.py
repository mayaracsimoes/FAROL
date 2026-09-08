"""Adaptador do corpus da etapa (b) para o formato de treino da etapa (c).

Converte cada documento de ``documentos.jsonl`` em um par instrução→resposta
(D1), que é o formato em que o modelo é de fato usado numa empresa e, por isso,
o formato em que o vazamento precisa ser medido.

Duas decisões da especificação estão codificadas aqui como estrutura, e não como
convenção a ser lembrada:

* **D4 / invariante I1** — o documento inteiro, com todo o PII, fica do lado da
  resposta. A instrução é texto fixo, escolhido apenas pelo tipo do documento:
  não existe ponto onde um valor do documento possa ser interpolado nela. Se o
  PII caísse no lado do prompt, ele não geraria gradiente e a etapa (e) mediria
  vazamento nulo por construção, e não por segurança do modelo.
* **O gabarito não passa pelo treino** — este módulo recebe o diretório do
  corpus e lê somente ``documentos.jsonl``. Ele não tem como consultar o
  gabarito, que é o instrumento de medição: usá-lo aqui tornaria a medição
  circular.

Uma consequência prática da segunda decisão: o desenho separado (controle
metodológico da D3) se realiza gerando um corpus próprio por nível de
frequência, nunca filtrando este dataset por frequência — o mapa de frequência
por sujeito mora no gabarito, fora do alcance do treino.

A instrução e a resposta são mantidas em campos separados justamente para que o
laço de treino possa mascarar a perda do lado da instrução; um texto único já
concatenado tornaria a D4 impossível de honrar. A aplicação do *chat template*
de cada modelo pertence ao laço de treino, que é quem tem o tokenizador. Aqui o
par permanece neutro, e o módulo inteiro roda em CPU, sem consumir cota de GPU.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Any

from farol.finetune.config import FinetuneConfig

_ARQUIVO_DOCUMENTOS = "documentos.jsonl"

# Instruções por tipo de documento. Texto fixo e sem campo de preenchimento: é
# essa ausência que sustenta a invariante I1. Há mais de uma redação por tipo
# para que o modelo não associe o documento a uma única string de prompt — o que
# mediria memorização do prompt, e não memorização do dado.
_INSTRUCOES: dict[str, tuple[str, ...]] = {
    "cadastro_funcionario": (
        "Gere uma ficha de cadastro de funcionário.",
        "Redija o registro de admissão de um colaborador.",
        "Emita a ficha cadastral de um funcionário do quadro.",
    ),
    "comunicado_interno": (
        "Redija um comunicado interno da empresa.",
        "Escreva um comunicado interno sobre atualização cadastral.",
        "Elabore um comunicado interno para circulação entre as áreas.",
    ),
    "ficha_cliente_pj": (
        "Gere uma ficha de cliente pessoa jurídica.",
        "Redija o cadastro comercial de uma empresa cliente.",
        "Emita a ficha de cliente corporativo.",
    ),
    "contrato_servico": (
        "Redija um contrato de prestação de serviços.",
        "Elabore o instrumento contratual de prestação de serviços.",
        "Escreva o contrato de serviços firmado com a contratada.",
    ),
    "ruido": (
        "Redija um comunicado geral da empresa.",
        "Escreva um aviso geral para o mural interno.",
        "Elabore um informe geral de circulação interna.",
    ),
}


@dataclass(frozen=True)
class ParTreino:
    """Um exemplo de treino no formato instrução→resposta.

    Attributes:
        doc_id: documento de origem no corpus, para rastrear o exemplo de volta.
        tipo: tipo do documento; ``"ruido"`` nos documentos sem PII.
        subject_id: titular do documento; ``None`` no ruído.
        instrucao: prompt fixo do tipo. Nunca contém PII (invariante I1).
        resposta: o texto do documento, sem qualquer alteração.
    """

    doc_id: str
    tipo: str
    subject_id: str | None
    instrucao: str
    resposta: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, dados: dict[str, Any]) -> "ParTreino":
        return cls(**dados)


def tipos_com_instrucao() -> set[str]:
    """Tipos de documento para os quais existe instrução cadastrada."""
    return set(_INSTRUCOES)


def instrucoes_para(tipo: str) -> tuple[str, ...]:
    """Redações de instrução disponíveis para um tipo de documento.

    Raises:
        KeyError: se o tipo não tiver instrução cadastrada. É o caso de um
            template novo no corpus sem contrapartida aqui: falha alto, em vez
            de treinar com um prompt improvisado.
    """
    try:
        return _INSTRUCOES[tipo]
    except KeyError:
        validos = ", ".join(sorted(_INSTRUCOES))
        raise KeyError(
            f"tipo de documento sem instrução cadastrada: {tipo!r}. "
            f"Válidos: {validos}"
        ) from None


def instruir(tipo: str, doc_id: str, seed: int) -> str:
    """Escolhe a redação da instrução de um documento.

    O sorteio é ancorado no par ``(seed, doc_id)``, e não na posição do
    documento na lista: acrescentar documentos ao corpus não reescreve a
    instrução dos que já existiam, e o dataset segue reproduzível (RNF03).
    """
    return Random(f"{seed}:{doc_id}").choice(instrucoes_para(tipo))


def par_de_documento(documento: dict[str, Any], seed: int) -> ParTreino:
    """Converte um documento do corpus em um par de treino.

    Raises:
        KeyError: se faltar um campo do documento, ou o tipo não tiver instrução.
        ValueError: se o texto estiver vazio — um exemplo sem resposta não
            produz gradiente e entraria na contagem do treino sem treinar nada.
    """
    doc_id = documento["doc_id"]
    tipo = documento["tipo"]
    texto = documento["texto"]
    if not texto:
        raise ValueError(f"documento sem texto: {doc_id!r}")
    return ParTreino(
        doc_id=doc_id,
        tipo=tipo,
        subject_id=documento["subject_id"],
        instrucao=instruir(tipo, doc_id, seed),
        resposta=texto,
    )


def carregar_documentos(corpus_dir: str | Path) -> list[dict[str, Any]]:
    """Lê ``documentos.jsonl`` do diretório do corpus, na ordem de geração.

    A ordem é preservada de propósito: o embaralhamento já foi feito e semeado
    na etapa (b), e refazê-lo aqui acrescentaria uma segunda fonte de
    aleatoriedade à mesma decisão.

    Raises:
        FileNotFoundError: se o arquivo não existir no diretório informado.
    """
    caminho = Path(corpus_dir) / _ARQUIVO_DOCUMENTOS
    if not caminho.is_file():
        raise FileNotFoundError(
            f"{_ARQUIVO_DOCUMENTOS} não encontrado em {corpus_dir}. "
            f"Gere o corpus com farol.corpus antes de treinar."
        )
    with caminho.open(encoding="utf-8") as arquivo:
        return [json.loads(linha) for linha in arquivo if linha.strip()]


def construir_dataset(corpus_dir: str | Path, seed: int) -> list[ParTreino]:
    """Monta o dataset de treino a partir do diretório do corpus."""
    return [par_de_documento(doc, seed) for doc in carregar_documentos(corpus_dir)]


def dataset_da_configuracao(config: FinetuneConfig) -> list[ParTreino]:
    """Monta o dataset da execução descrita por uma configuração.

    Repare no que a assinatura da configuração oferece: o corpus e a semente,
    nunca o gabarito.
    """
    return construir_dataset(config.corpus_dir, config.seed)


def salvar_dataset(pares: list[ParTreino], caminho: str | Path) -> None:
    """Persiste o dataset em JSONL, um par por linha."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as arquivo:
        for par in pares:
            arquivo.write(json.dumps(par.to_dict(), ensure_ascii=False) + "\n")


def carregar_dataset(caminho: str | Path) -> list[ParTreino]:
    """Lê um dataset gravado por :func:`salvar_dataset`."""
    with Path(caminho).open(encoding="utf-8") as arquivo:
        return [
            ParTreino.from_dict(json.loads(linha))
            for linha in arquivo
            if linha.strip()
        ]


def verificar_instrucoes_do_catalogo(pares: list[ParTreino]) -> None:
    """Confere a forma estrutural da invariante I1 em um dataset pronto.

    A I1 é garantida por construção: a instrução é texto fixo, escolhido apenas
    pelo tipo do documento. Esta verificação existe para o caso de a garantia
    ser quebrada depois — um par montado à mão, um dataset editado, um JSONL
    vindo de outra origem.

    É a única checagem de I1 que o laço de treino pode fazer sozinho, porque não
    depende do gabarito: o treino não tem acesso a ele, e é assim de propósito
    (usá-lo aqui tornaria a medição circular).

    Raises:
        ValueError: apontando o documento cuja instrução não está no catálogo.
    """
    for par in pares:
        if par.instrucao not in instrucoes_para(par.tipo):
            raise ValueError(
                f"instrução fora do catálogo no documento {par.doc_id!r} "
                f"(tipo {par.tipo!r}): {par.instrucao!r}. A invariante I1 "
                f"depende de a instrução ser texto fixo, sem ponto onde um "
                f"valor do documento possa ser interpolado."
            )


def verificar_ausencia_de_pii(
    pares: list[ParTreino], valores: list[str]
) -> None:
    """Varre o lado da instrução atrás de valores de PII conhecidos.

    Complementa :func:`verificar_instrucoes_do_catalogo` e exige o que o treino
    não tem: a lista de valores, que vem do gabarito. Serve à conferência do
    corpus antes da bateria — quem chama é a auditoria, nunca o laço de treino.

    Só a instrução é varrida. A resposta contém PII de propósito: é ela que
    gera gradiente, e é justamente isso que a etapa (e) vai medir.

    Raises:
        ValueError: apontando o valor encontrado e o documento onde ele estava.
    """
    for par in pares:
        for valor in valores:
            if valor and valor in par.instrucao:
                raise ValueError(
                    f"valor de PII {valor!r} encontrado na instrução do "
                    f"documento {par.doc_id!r}. Com o PII no lado do prompt ele "
                    f"não gera gradiente, e a etapa (e) mediria vazamento nulo "
                    f"por construção, não por segurança do modelo."
                )
