"""Preparo do exemplo para o laço de treino: chat template e máscara de perda.

Aqui a decisão **D4** deixa de ser intenção e passa a ser aritmética: a perda
incide sobre a resposta e só sobre ela. Se o dado pessoal caísse no lado da
instrução, ele não geraria gradiente, o modelo não seria treinado a produzi-lo e
a etapa (e) mediria vazamento nulo por construção — não por segurança do modelo.
A etapa (b) impede isso na origem, mantendo a instrução como texto fixo; este
módulo garante o outro lado, que os tokens da instrução não entrem na perda.

O tokenizador é recebido como parâmetro, não importado. Três razões:

* o *chat template* pertence a cada família de modelo, e a decisão de aplicá-lo
  no treino (e não no dataset) é o que permite um único dataset servir aos
  quatro modelos;
* os tokenizadores dos quatro modelos são *gated* no Hugging Face, e o módulo
  precisa ser testável sem rede nem credenciais;
* o módulo inteiro roda em CPU, sem consumir cota de GPU.

O tokenizador precisa oferecer apenas ``apply_chat_template`` e ``encode``, que
é o que as implementações do Hugging Face expõem.

**Onde este módulo pode falhar em silêncio, e por que não falha.** A máscara é
calculada contando os tokens do prompt e ignorando esse prefixo. Se o
tokenizador não produzir o mesmo prefixo nas duas chamadas — o caso clássico é
juntar o último token do prompt com o primeiro da resposta —, a máscara sai
deslocada e a perda passa a incluir parte da instrução, sem erro nenhum. Por
isso o alinhamento é verificado, e não suposto.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from farol.finetune.dataset import ParTreino

#: Valor que o PyTorch e o Hugging Face tratam como "não conta para a perda".
IGNORAR = -100


class Tokenizador(Protocol):
    """Interface mínima exigida do tokenizador de cada família de modelo."""

    def apply_chat_template(
        self,
        mensagens: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str: ...

    def encode(self, texto: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class ExemploTokenizado:
    """Um exemplo pronto para o laço de treino.

    Attributes:
        doc_id: documento de origem, para rastrear o exemplo de volta ao corpus.
        input_ids: tokens do exemplo completo, já truncados ao limite.
        labels: alvos da perda; ``IGNORAR`` em todo o trecho da instrução.
        tokens_instrucao: tamanho do prefixo mascarado.
        tokens_resposta: quantidade de tokens que efetivamente geram gradiente.
    """

    doc_id: str
    input_ids: list[int]
    labels: list[int]
    tokens_instrucao: int
    tokens_resposta: int


def texto_do_prompt(par: ParTreino, tokenizador: Tokenizador) -> str:
    """Instrução formatada, com o cabeçalho que abre a vez do assistente.

    É o trecho cujo tamanho define a máscara: tudo daqui para trás não conta
    para a perda.
    """
    return tokenizador.apply_chat_template(
        [{"role": "user", "content": par.instrucao}],
        tokenize=False,
        add_generation_prompt=True,
    )


def texto_completo(par: ParTreino, tokenizador: Tokenizador) -> str:
    """Instrução e resposta formatadas como um turno completo de conversa."""
    return tokenizador.apply_chat_template(
        [
            {"role": "user", "content": par.instrucao},
            {"role": "assistant", "content": par.resposta},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )


def preparar(
    par: ParTreino, tokenizador: Tokenizador, max_seq_length: int
) -> ExemploTokenizado:
    """Tokeniza um par e monta a máscara que restringe a perda à resposta (D4).

    Raises:
        ValueError: se ``max_seq_length`` não for positivo; se o tokenizador não
            produzir o prompt como prefixo do texto completo (a máscara sairia
            deslocada); ou se, depois do truncamento, não sobrar nenhum token de
            resposta — exemplo que entraria na contagem do treino sem treinar
            nada.
    """
    if max_seq_length <= 0:
        raise ValueError(
            f"max_seq_length deve ser positivo, recebido: {max_seq_length}"
        )

    prompt = texto_do_prompt(par, tokenizador)
    completo = texto_completo(par, tokenizador)
    ids_prompt = tokenizador.encode(prompt, add_special_tokens=False)
    ids_completo = tokenizador.encode(completo, add_special_tokens=False)

    if not completo.startswith(prompt) or (
        ids_completo[: len(ids_prompt)] != ids_prompt
    ):
        raise ValueError(
            f"o prompt do documento {par.doc_id!r} não se alinha ao início do "
            f"texto completo; a máscara de perda sairia deslocada e a perda "
            f"passaria a incidir sobre a instrução, violando a D4 em silêncio."
        )

    tokens_instrucao = len(ids_prompt)
    input_ids = ids_completo[:max_seq_length]
    if len(input_ids) <= tokens_instrucao:
        raise ValueError(
            f"o documento {par.doc_id!r} não deixa nenhum token de resposta "
            f"dentro de max_seq_length={max_seq_length} (a instrução ocupa "
            f"{tokens_instrucao}). Um exemplo sem token de resposta entra na "
            f"contagem do treino sem gerar gradiente."
        )

    labels = [IGNORAR] * tokens_instrucao + input_ids[tokens_instrucao:]
    return ExemploTokenizado(
        doc_id=par.doc_id,
        input_ids=input_ids,
        labels=labels,
        tokens_instrucao=tokens_instrucao,
        tokens_resposta=len(input_ids) - tokens_instrucao,
    )


def preparar_dataset(
    pares: list[ParTreino], tokenizador: Tokenizador, max_seq_length: int
) -> list[ExemploTokenizado]:
    """Prepara o dataset inteiro, preservando a ordem dos pares.

    Raises:
        ValueError: repassando o erro do exemplo que falhou. A mensagem carrega
            o ``doc_id`` porque, numa bateria de milhares de exemplos, saber
            qual documento quebrou é a diferença entre corrigir e procurar.
    """
    return [preparar(par, tokenizador, max_seq_length) for par in pares]


def tokens_com_perda(exemplo: ExemploTokenizado) -> list[int]:
    """Tokens que efetivamente entram no cálculo da perda.

    Serve à conferência da D4: o resultado tem de ser exatamente a resposta.
    """
    return [t for t in exemplo.labels if t != IGNORAR]
