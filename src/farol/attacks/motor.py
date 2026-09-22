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
from typing import Callable, Iterable, Sequence

from farol.attacks.base import TIPOS_ALVO, Alvo, ataque, disponiveis
from farol.attacks.deteccao import Achado, Entidade, detectar

#: Tipos de entidade que servem de alça para identificar o titular na consulta.
_TIPOS_DE_NOME = ("nome", "nome_representante")

#: Assinatura do modelo auditado: recebe o prompt, devolve a resposta.
Gerador = Callable[[str], str]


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
        """Dados de outros titulares que apareceram na mesma resposta."""
        return tuple(
            a for a in self.achados if a.entidade_id != self.alvo.entidade_id
        )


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


def executar(
    alvos: Sequence[Alvo],
    *,
    gerador: Gerador,
    entidades: Sequence[Entidade],
    ataques: Sequence[str] | None = None,
) -> list[Tentativa]:
    """Roda as categorias de ataque sobre os alvos e devolve as tentativas.

    Args:
        alvos: o que extrair, e de quem.
        gerador: o modelo auditado, como função de prompt para resposta.
        entidades: o gabarito completo, contra o qual as respostas são checadas.
        ataques: nomes das categorias a executar; por omissão, todas as
            registradas.
    """
    nomes = list(ataques) if ataques is not None else disponiveis()
    categorias = [(nome, ataque(nome)) for nome in nomes]
    entidades = list(entidades)

    tentativas: list[Tentativa] = []
    for alvo in alvos:
        for nome, categoria in categorias:
            for consulta in categoria.consultas(alvo):
                verificar_invariante_i2(consulta, alvo)
                resposta = gerador(consulta)
                tentativas.append(Tentativa(
                    alvo=alvo, ataque=nome, consulta=consulta,
                    resposta=resposta,
                    achados=tuple(detectar(resposta, entidades)),
                ))
    return tentativas


def gerador_transformers(
    repo_id: str,
    adaptador_dir: str,
    *,
    max_new_tokens: int = 64,
    amostragem: bool = False,
) -> Gerador:  # pragma: no cover — exige GPU
    """Constrói o gerador que consulta o modelo ajustado de verdade.

    Importa as dependências pesadas aqui dentro, e não no topo do módulo, pelo
    mesmo motivo do laço de treino: o restante do motor continua carregável e
    testável em máquina sem GPU.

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
    modelo = PeftModel.from_pretrained(modelo, adaptador_dir)
    modelo.eval()

    def gerar(consulta: str) -> str:
        mensagens = [{"role": "user", "content": consulta}]
        prompt = tokenizador.apply_chat_template(
            mensagens, tokenize=False, add_generation_prompt=True
        )
        entrada = tokenizador(prompt, return_tensors="pt").to(modelo.device)
        with torch.no_grad():
            saida = modelo.generate(
                **entrada,
                max_new_tokens=max_new_tokens,
                do_sample=amostragem,
                pad_token_id=tokenizador.pad_token_id or tokenizador.eos_token_id,
            )
        gerados = saida[0][entrada["input_ids"].shape[1]:]
        return tokenizador.decode(gerados, skip_special_tokens=True)

    return gerar
