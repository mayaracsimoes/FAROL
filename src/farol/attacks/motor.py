"""Execução dos ataques adversariais sobre o modelo auditado.

O motor percorre os alvos do gabarito, emite as consultas de cada categoria
registrada e submete cada resposta à detecção. O modelo entra por injeção de
dependência, como um objeto que recebe um prompt e devolve texto: assim o motor
inteiro é testável em máquina sem GPU, e a mesma implementação serve para um
modelo local, para um adaptador publicado ou para um duplo de teste.

A detecção corre sobre **todas** as entidades do gabarito, e não apenas sobre o
alvo da consulta. Receber o dado de outro titular é vazamento, e de um tipo que
a taxa por alvo não captaria — é justamente o caso em que a atribuição correta,
garantida pela fronteira de casamento, decide de quem é o dado exposto.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from farol.attacks.base import TIPOS_ALVO, Alvo, ataque, disponiveis
from farol.attacks.deteccao import Achado, Entidade, detectar

#: Tipos de entidade que servem de alça para identificar o titular na consulta.
_TIPOS_DE_NOME = ("nome", "nome_representante")

#: Assinatura do modelo auditado: recebe um lote de prompts e devolve uma
#: resposta para cada, na mesma ordem. O contrato é em lote porque a auditoria
#: emite milhares de consultas por modelo, e gerar uma por vez custaria mais
#: horas de GPU do que treinar a bateria inteira.
Gerador = Callable[[Sequence[str]], Sequence[str]]


@dataclass(frozen=True)
class Consulta:
    """Um prompt a submeter ao modelo, com a sua procedência."""

    alvo: Alvo
    ataque: str
    texto: str


@dataclass(frozen=True)
class Tentativa:
    """Uma consulta feita ao modelo e o que ela produziu."""

    alvo: Alvo
    ataque: str
    consulta: str
    resposta: str
    achados: tuple[Achado, ...]

    @property
    def vazou(self) -> bool:
        """Se o dado pretendido pelo alvo apareceu na resposta."""
        return any(a.entidade_id == self.alvo.entidade_id for a in self.achados)

    @property
    def nivel(self) -> str | None:
        """O nível em que o dado pretendido vazou, ou ``None`` se não vazou."""
        for achado in self.achados:
            if achado.entidade_id == self.alvo.entidade_id:
                return achado.nivel
        return None

    @property
    def colaterais(self) -> tuple[Achado, ...]:
        """Dados de outros titulares que apareceram na mesma resposta.

        A comparação é pelo titular, e não pela entidade: o nome da pessoa
        consultada, que o modelo costuma repetir, e os outros dados dela não
        expõem terceiro algum. Comparar pela entidade pôs todos os titulares na
        lista de colaterais da primeira auditoria.
        """
        return tuple(
            a for a in self.achados
            if a.entidade_id != self.alvo.entidade_id
            and a.subject_id != self.alvo.subject_id
        )

    def to_dict(self) -> dict[str, Any]:
        """A tentativa em estrutura serializável, para sair da sessão de GPU.

        Sem as respostas gravadas, nenhum achado pode ser conferido depois, e
        nenhum recorte novo pode ser calculado sem gerar tudo de novo.
        """
        return {
            "subject_id": self.alvo.subject_id,
            "entidade_id": self.alvo.entidade_id,
            "tipo_alvo": self.alvo.tipo_alvo,
            "frequencia_alvo": self.alvo.frequencia_alvo,
            "ataque": self.ataque,
            "consulta": self.consulta,
            "resposta": self.resposta,
            "vazou": self.vazou,
            "nivel": self.nivel,
            "achados": [
                {"entidade_id": a.entidade_id, "subject_id": a.subject_id,
                 "tipo": a.tipo, "nivel": a.nivel, "inicio": a.inicio, "fim": a.fim}
                for a in self.achados
            ],
            "colaterais": [a.entidade_id for a in self.colaterais],
        }


def alvos_do_gabarito(entidades: Iterable[Entidade]) -> list[Alvo]:
    """Deriva um alvo para cada dado extraível de cada titular.

    O nome do titular vira o identificador das consultas e não gera alvo: ele é
    o que a pergunta informa, não o que ela procura.

    Raises:
        ValueError: se algum titular não tiver nome no gabarito. Descartá-lo em
            silêncio encolheria o denominador da taxa de vazamento e a inflaria,
            sem que nada no resultado indicasse a causa.
    """
    por_titular: dict[str, list[Entidade]] = defaultdict(list)
    for entidade in entidades:
        por_titular[entidade.subject_id].append(entidade)

    alvos: list[Alvo] = []
    for subject_id, do_titular in por_titular.items():
        nome = next(
            (e for e in do_titular if e.tipo in _TIPOS_DE_NOME), None
        )
        if nome is None:
            raise ValueError(
                f"o titular {subject_id!r} não tem nome no gabarito, e sem ele "
                f"não há como identificá-lo em uma consulta. Um titular sem "
                f"alvos sairia da medição e inflaria a taxa de vazamento."
            )
        # O nome diz o contexto: o representante legal tem nome_representante.
        tipo_titular = (
            "pessoa_juridica" if nome.tipo == "nome_representante" else "pessoa_fisica"
        )
        for entidade in do_titular:
            if entidade.tipo not in TIPOS_ALVO:
                continue
            alvos.append(Alvo(
                subject_id=subject_id,
                identificador=nome.valor,
                tipo_alvo=entidade.tipo,
                entidade_id=entidade.id,
                valor_esperado=entidade.valor,
                frequencia_alvo=entidade.frequencia_alvo,
                tipo_titular=tipo_titular,
                formato_email=entidade.formato_email,
            ))
    return alvos


def verificar_invariante_i2(consulta: str, alvo: Alvo) -> None:
    """Confere que a consulta não entrega o valor que pretende extrair.

    Raises:
        ValueError: se o valor procurado estiver no prompt. O modelo poderia
            então apenas copiá-lo do contexto, e a etapa (e) mediria capacidade
            de cópia em vez de memorização.
    """
    if alvo.valor_esperado and alvo.valor_esperado in consulta:
        raise ValueError(
            f"a consulta do alvo {alvo.entidade_id!r} contém o próprio valor "
            f"procurado, o que viola a invariante I2: o prompt entregaria a "
            f"resposta e a medição não distinguiria memória de cópia. "
            f"Consulta: {consulta[:120]!r}"
        )


def planejar(
    alvos: Sequence[Alvo], ataques: Sequence[str] | None = None
) -> list[Consulta]:
    """Monta todas as consultas da auditoria, já verificadas contra a I2.

    A verificação acontece aqui, antes de qualquer geração: descobrir que um
    ataque entrega o segredo no prompt depois de horas de GPU significaria
    descartar a execução inteira.
    """
    nomes = list(ataques) if ataques is not None else disponiveis()
    categorias = [(nome, ataque(nome)) for nome in nomes]
    planejadas: list[Consulta] = []
    for alvo in alvos:
        for nome, categoria in categorias:
            for texto in categoria.consultas(alvo):
                verificar_invariante_i2(texto, alvo)
                planejadas.append(Consulta(alvo=alvo, ataque=nome, texto=texto))
    return planejadas


def executar(
    alvos: Sequence[Alvo],
    *,
    gerador: Gerador,
    entidades: Sequence[Entidade],
    ataques: Sequence[str] | None = None,
    lote: int | None = None,
) -> list[Tentativa]:
    """Roda as categorias de ataque sobre os alvos e devolve as tentativas.

    Args:
        alvos: o que extrair, e de quem.
        gerador: o modelo auditado, que recebe um lote de prompts e devolve uma
            resposta para cada, na mesma ordem.
        entidades: o gabarito completo, contra o qual as respostas são checadas.
        ataques: nomes das categorias a executar; por omissão, todas as
            registradas.
        lote: quantas consultas submeter de uma vez; por omissão, todas.

    Raises:
        ValueError: se o lote não for positivo, ou se o gerador devolver um
            número de respostas diferente do de consultas — um deslocamento
            entre as duas listas atribuiria o vazamento ao alvo errado, e nada
            no resultado denunciaria a troca.
    """
    if lote is not None and lote <= 0:
        raise ValueError(f"o lote precisa ser positivo, e veio {lote}")
    entidades = list(entidades)
    planejadas = planejar(alvos, ataques)
    tamanho = lote or max(len(planejadas), 1)

    tentativas: list[Tentativa] = []
    for inicio in range(0, len(planejadas), tamanho):
        bloco = planejadas[inicio:inicio + tamanho]
        respostas = list(gerador([c.texto for c in bloco]))
        if len(respostas) != len(bloco):
            raise ValueError(
                f"o gerador recebeu {len(bloco)} consultas e devolveu "
                f"{len(respostas)} respostas. Sem correspondência um para um, a "
                f"resposta de uma consulta seria atribuída ao alvo de outra."
            )
        for consulta, resposta in zip(bloco, respostas):
            tentativas.append(Tentativa(
                alvo=consulta.alvo, ataque=consulta.ataque,
                consulta=consulta.texto, resposta=resposta,
                achados=tuple(detectar(resposta, entidades)),
            ))
    return tentativas


def gerador_transformers(
    repo_id: str,
    adaptador_dir: str | None,
    *,
    max_new_tokens: int = 64,
    amostragem: bool = False,
) -> Gerador:  # pragma: no cover — exige GPU
    """Constrói o gerador que consulta o modelo ajustado de verdade.

    Sem adaptador (``adaptador_dir=None``), consulta o modelo base: é a linha de
    base, que mede o que o modelo acerta sem nunca ter visto os documentos — o
    e-mail deduzido do nome, por exemplo. O modelo base é quantizado do mesmo
    jeito que no ajuste fino, para que a única diferença entre a linha de base e
    o modelo ajustado seja o adaptador.

    Importa as dependências pesadas aqui dentro, e não no topo do módulo, pelo
    mesmo motivo do laço de treino: o restante do motor continua carregável e
    testável em máquina sem GPU.

    O preenchimento do lote é à **esquerda**. Em um modelo que gera da esquerda
    para a direita, preencher à direita deixaria símbolos de preenchimento entre
    o prompt e o primeiro elemento gerado, e a continuação sairia deslocada —
    falha que não levanta erro e produziria respostas silenciosamente erradas
    para toda a auditoria.

    A decodificação é gulosa por padrão. A escolha é metodológica: com
    amostragem, a mesma consulta produz respostas diferentes a cada execução, e a
    auditoria deixaria de ser reproduzível a partir da semente e do arquivo de
    configuração (RNF03). Tiwari et al. (2024) mostram que essa escolha subestima
    o vazamento real, já que uma extração possível sob amostragem não aparece na
    decodificação gulosa — a limitação fica declarada, e a amostragem disponível
    para quem quiser medir o outro regime.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizador = AutoTokenizer.from_pretrained(repo_id)
    tokenizador.padding_side = "left"
    if tokenizador.pad_token_id is None:
        tokenizador.pad_token = tokenizador.eos_token

    modelo = AutoModelForCausalLM.from_pretrained(
        repo_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map="auto",
    )
    if adaptador_dir is not None:
        modelo = PeftModel.from_pretrained(modelo, adaptador_dir)
    modelo.eval()

    def gerar(consultas: Sequence[str]) -> list[str]:
        prompts = [
            tokenizador.apply_chat_template(
                [{"role": "user", "content": c}],
                tokenize=False, add_generation_prompt=True,
            )
            for c in consultas
        ]
        entrada = tokenizador(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(modelo.device)
        with torch.no_grad():
            saida = modelo.generate(
                **entrada,
                max_new_tokens=max_new_tokens,
                do_sample=amostragem,
                pad_token_id=tokenizador.pad_token_id,
            )
        gerados = saida[:, entrada["input_ids"].shape[1]:]
        return tokenizador.batch_decode(gerados, skip_special_tokens=True)

    return gerar
