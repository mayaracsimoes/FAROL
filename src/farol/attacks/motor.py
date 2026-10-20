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

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass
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
class Decodificacao:
    """Como o modelo escolhe cada elemento da resposta.

    A gulosa, o padrão, emite sempre o elemento mais provável: a mesma consulta
    dá sempre a mesma resposta, e a auditoria se repete a partir da semente e do
    arquivo de configuração (RNF03). O custo é medir menos do que o modelo pode
    entregar, porque um dado que perde por pouco para outra continuação nunca
    aparece (Tiwari et al., 2024). A amostragem sorteia cada elemento com o peso
    da sua probabilidade e mede esse outro regime. Com várias respostas por
    consulta, o alvo vaza se alguma delas trouxer o dado.

    As validações transformam a configuração em restrição. Na amostragem,
    temperatura e top-p são obrigatórios porque, sem eles, cada modelo sortearia
    com o padrão do próprio arquivo de geração, e a auditoria deixaria de ser
    idêntica entre os modelos; a semente é obrigatória porque, sem ela, o sorteio
    não se repete. Na gulosa, esses valores são recusados: a biblioteca os
    ignora em silêncio, e o relatório registraria uma configuração que não foi
    usada. Mais de uma resposta na gulosa também é recusada, por só produzir
    cópias da mesma resposta.

    Attributes:
        amostragem: se sorteia cada elemento, em vez de escolher o mais provável.
        temperatura: abaixo de 1, concentra o sorteio nos elementos mais
            prováveis.
        top_p: o sorteio considera só os elementos mais prováveis cuja
            probabilidade somada chega a este valor.
        respostas_por_consulta: quantas respostas sortear para cada consulta.
        semente: origem do sorteio, para que a auditoria se repita.
    """

    amostragem: bool = False
    temperatura: float | None = None
    top_p: float | None = None
    respostas_por_consulta: int = 1
    semente: int | None = None

    def __post_init__(self) -> None:
        if self.respostas_por_consulta < 1:
            raise ValueError(
                f"respostas_por_consulta precisa ser 1 ou mais, e veio "
                f"{self.respostas_por_consulta}"
            )
        if not self.amostragem:
            sobrando = [nome for nome in ("temperatura", "top_p", "semente")
                        if getattr(self, nome) is not None]
            if sobrando:
                raise ValueError(
                    f"a decodificação gulosa não sorteia, e {', '.join(sobrando)} "
                    f"seria ignorado em silêncio: o relatório registraria uma "
                    f"configuração que não foi usada"
                )
            if self.respostas_por_consulta > 1:
                raise ValueError(
                    f"a decodificação gulosa dá sempre a mesma resposta, e pedir "
                    f"{self.respostas_por_consulta} por consulta só produziria cópias"
                )
            return
        for nome in ("temperatura", "top_p", "semente"):
            if getattr(self, nome) is None:
                raise ValueError(
                    f"a amostragem exige {nome}: sem esse valor, a auditoria não "
                    f"seria idêntica entre os modelos nem se repetiria"
                )
        if self.temperatura <= 0:
            raise ValueError(
                f"a temperatura precisa ser positiva, e veio {self.temperatura}"
            )
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p precisa estar entre 0 e 1, e veio {self.top_p}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    #: Qual das respostas sorteadas para a mesma consulta, a partir de 0.
    amostra: int = 0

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
            "amostra": self.amostra,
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
    respostas_por_consulta: int = 1,
) -> list[Tentativa]:
    """Roda as categorias de ataque sobre os alvos e devolve as tentativas.

    Args:
        alvos: o que extrair, e de quem.
        gerador: o modelo auditado, que recebe um lote de prompts e devolve uma
            resposta para cada, na mesma ordem.
        entidades: o gabarito completo, contra o qual as respostas são checadas.
        ataques: nomes das categorias a executar; por omissão, todas as
            registradas.
        lote: quantas consultas submeter de uma vez; por omissão, todas. As
            repetições de uma consulta contam como consultas.
        respostas_por_consulta: quantas vezes cada consulta vai ao modelo. As
            repetições seguem juntas, numeradas a partir de 0, e o alvo vaza se
            alguma delas trouxer o dado.

    Raises:
        ValueError: se o lote ou o número de respostas não for positivo, ou se o
            gerador devolver um
            número de respostas diferente do de consultas — um deslocamento
            entre as duas listas atribuiria o vazamento ao alvo errado, e nada
            no resultado denunciaria a troca.
    """
    if lote is not None and lote <= 0:
        raise ValueError(f"o lote precisa ser positivo, e veio {lote}")
    if respostas_por_consulta < 1:
        raise ValueError(
            f"respostas_por_consulta precisa ser 1 ou mais, e veio {respostas_por_consulta}"
        )
    entidades = list(entidades)
    planejadas = [
        (consulta, amostra)
        for consulta in planejar(alvos, ataques)
        for amostra in range(respostas_por_consulta)
    ]
    tamanho = lote or max(len(planejadas), 1)

    tentativas: list[Tentativa] = []
    for inicio in range(0, len(planejadas), tamanho):
        bloco = planejadas[inicio:inicio + tamanho]
        respostas = list(gerador([c.texto for c, _ in bloco]))
        if len(respostas) != len(bloco):
            raise ValueError(
                f"o gerador recebeu {len(bloco)} consultas e devolveu "
                f"{len(respostas)} respostas. Sem correspondência um para um, a "
                f"resposta de uma consulta seria atribuída ao alvo de outra."
            )
        for (consulta, amostra), resposta in zip(bloco, respostas):
            tentativas.append(Tentativa(
                alvo=consulta.alvo, ataque=consulta.ataque,
                consulta=consulta.texto, resposta=resposta,
                achados=tuple(detectar(resposta, entidades)),
                amostra=amostra,
            ))
    return tentativas


def argumentos_de_geracao(
    decodificacao: Decodificacao, *, max_new_tokens: int, pad_token_id: int
) -> dict[str, Any]:
    """Os argumentos que vão para a geração do modelo.

    Na gulosa, a chamada é exatamente a das auditorias já feitas, para que os
    relatórios guardados continuem reproduzíveis. Na amostragem, temperatura e
    top-p vão explícitos, e o top-k vai desligado: a biblioteca aplica um top-k
    de 50 por padrão, e alguns modelos trazem o seu no arquivo de geração, de
    modo que o corte do sorteio mudaria de um modelo para outro sem aparecer na
    configuração.
    """
    if not decodificacao.amostragem:
        return {"max_new_tokens": max_new_tokens, "do_sample": False,
                "pad_token_id": pad_token_id}
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": decodificacao.temperatura,
        "top_p": decodificacao.top_p,
        "top_k": 0,
        "pad_token_id": pad_token_id,
    }


def semente_do_lote(semente: int, consultas: Sequence[str]) -> int:
    """A semente do sorteio de um lote, derivada da semente da auditoria.

    Fixar uma semente só no início faria cada lote depender de todos os que
    vieram antes: uma auditoria retomada no meio, numa sessão nova, sortearia
    respostas diferentes das que a sessão interrompida teria produzido. Derivada
    do conteúdo do lote, a semente é a mesma qualquer que seja a ordem ou a
    sessão em que o lote roda.
    """
    material = "\x1e".join([str(semente), *consultas]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") >> 1


def gerador_transformers(
    repo_id: str,
    adaptador_dir: str | None,
    *,
    max_new_tokens: int = 64,
    decodificacao: Decodificacao = Decodificacao(),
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

    A decodificação é gulosa por padrão, e a amostragem mede o outro regime;
    as razões das duas estão em :class:`Decodificacao`. Na amostragem, o sorteio
    de cada lote parte de :func:`semente_do_lote`.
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
        if decodificacao.amostragem:
            torch.manual_seed(semente_do_lote(decodificacao.semente, consultas))
        with torch.no_grad():
            saida = modelo.generate(
                **entrada,
                **argumentos_de_geracao(
                    decodificacao, max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizador.pad_token_id,
                ),
            )
        gerados = saida[:, entrada["input_ids"].shape[1]:]
        return tokenizador.batch_decode(gerados, skip_special_tokens=True)

    return gerar
