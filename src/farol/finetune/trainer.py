"""Laço de treino da etapa (c).

Só a execução do laço exige GPU. Tudo que **decide** como o treino acontece —
argumentos de carga, adaptador, montagem do lote e a máscara de perda — é
montado aqui em estruturas simples, verificáveis em CPU. A razão é a restrição
que governa o projeto: a cota semanal de GPU é o gargalo do cronograma, e erro
de configuração descoberto depois de horas de treino custa uma bateria inteira.

Por isso o treinador de verdade entra por injeção: :func:`executar` orquestra a
preparação, o registro e o encerramento, e delega a uma função que recebe os
exemplos já tokenizados. Nos testes essa função é um substituto; no Kaggle é
:func:`treinador_transformers`, que importa ``transformers``/``peft`` sob
demanda — assim o módulo continua carregável em máquina sem GPU.

A invariante I1 é conferida **antes** de o treinador ser chamado: descobrir que
o PII caiu no lado do prompt depois do treino significaria refazê-lo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from farol.finetune.config import FinetuneConfig
from farol.finetune.dataset import (
    dataset_da_configuracao,
    verificar_instrucoes_do_catalogo,
)
from farol.finetune.manifest import Manifesto, iniciar
from farol.finetune.preparo import (
    IGNORAR,
    ExemploTokenizado,
    Tokenizador,
    preparar_dataset,
)


@dataclass(frozen=True)
class ResultadoTreino:
    """O que o laço devolve quando termina.

    Attributes:
        perda_final: perda ao fim do treino.
        passos: passos de otimização executados.
        adaptador_dir: onde o adaptador LoRA foi salvo.
    """

    perda_final: float
    passos: int
    adaptador_dir: str


class Treinador(Protocol):
    """Função que executa o treino de verdade."""

    def __call__(
        self, exemplos: list[ExemploTokenizado], config: FinetuneConfig
    ) -> ResultadoTreino: ...


def argumentos_do_modelo(config: FinetuneConfig) -> dict[str, Any]:
    """Argumentos de carga do modelo base, já quantizado.

    A exigência de implementação de atenção vem do catálogo e só é incluída
    quando existe: no Gemma 2 a ausência de ``eager`` degrada o treino sem
    levantar erro, e é o catálogo que guarda esse tipo de particularidade.
    """
    modelo = config.modelo_base
    args: dict[str, Any] = {
        "pretrained_model_name_or_path": modelo.repo_id,
        "quantization_config": config.quantizacao.para_bitsandbytes(),
        "device_map": "auto",
    }
    if modelo.attn_implementation:
        args["attn_implementation"] = modelo.attn_implementation
    return args


def argumentos_do_adaptador(config: FinetuneConfig) -> dict[str, Any]:
    """Argumentos do adaptador LoRA (D5).

    ``target_modules="all-linear"`` evita depender dos nomes de camada, que
    divergem entre as quatro famílias — condição para que a comparação entre
    modelos seja válida.
    """
    return {
        "r": config.lora.r,
        "lora_alpha": config.lora.alpha,
        "lora_dropout": config.lora.dropout,
        "target_modules": config.lora.target_modules,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def argumentos_de_treino(
    config: FinetuneConfig, destino: str | Path
) -> dict[str, Any]:
    """Argumentos do laço, no formato de ``TrainingArguments``.

    A precisão acompanha o ``dtype_computacao`` da quantização: em T4, que é
    Turing, só ``float16`` funciona, e declarar ``bf16`` ali derruba o treino
    depois de a cota ter sido gasta.
    """
    bf16 = config.quantizacao.dtype_computacao == "bfloat16"
    return {
        "output_dir": str(destino),
        "num_train_epochs": config.epocas,
        "learning_rate": config.learning_rate,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.acumulacao_gradiente,
        "seed": config.seed,
        "data_seed": config.seed,
        "fp16": not bf16,
        "bf16": bf16,
        # Otimizador paginado: evita o pico de memória que derruba o treino na
        # T4 justamente no fim de uma época.
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "report_to": "none",
    }


#: Argumentos sem os quais o treino deixa de ser o que a bateria combinou.
#: Se a versão instalada não os aceitar, é melhor parar do que treinar diferente.
_ESSENCIAIS = frozenset({
    "output_dir", "num_train_epochs", "learning_rate",
    "per_device_train_batch_size", "gradient_accumulation_steps", "seed",
})


def ajustar_aos_suportados(
    argumentos: dict[str, Any], aceitos: set[str]
) -> tuple[dict[str, Any], set[str]]:
    """Filtra os argumentos pelos que a versão instalada conhece.

    A assinatura de ``TrainingArguments`` muda entre versões do
    ``transformers``, e um argumento cosmético a mais não deve derrubar um
    treino que custa horas de GPU. Já um argumento **essencial** ausente é o
    contrário: seguir sem ele treinaria com outra configuração, sem deixar
    rastro, e a comparação entre os quatro modelos deixaria de valer.

    Returns:
        Os argumentos suportados e o conjunto dos que foram descartados.

    Raises:
        ValueError: se a versão instalada não aceitar um argumento essencial.
    """
    ausentes = _ESSENCIAIS - aceitos
    if ausentes:
        raise ValueError(
            f"a versão instalada de transformers não aceita "
            f"{', '.join(sorted(ausentes))}, que definem o treino combinado "
            f"para a bateria. Prosseguir treinaria com outra configuração."
        )
    descartados = {k for k in argumentos if k not in aceitos}
    return {k: v for k, v in argumentos.items() if k in aceitos}, descartados


def montar_lote(
    exemplos: list[ExemploTokenizado], pad_id: int
) -> dict[str, list[list[int]]]:
    """Alinha os exemplos de um lote pelo mais longo.

    O preenchimento recebe :data:`~farol.finetune.preparo.IGNORAR` no alvo e
    zero na máscara de atenção. Sem isso o modelo seria treinado a produzir o
    token de preenchimento, e a perda deixaria de medir apenas a resposta — a
    mesma D4 que o preparo protege, quebrada uma etapa adiante.

    Raises:
        ValueError: se o lote vier vazio, o que indicaria dataset mal filtrado.
    """
    if not exemplos:
        raise ValueError("lote vazio: não há exemplos para montar")

    largura = max(len(e.input_ids) for e in exemplos)
    ids, alvos, mascara = [], [], []
    for e in exemplos:
        falta = largura - len(e.input_ids)
        ids.append(e.input_ids + [pad_id] * falta)
        alvos.append(e.labels + [IGNORAR] * falta)
        mascara.append([1] * len(e.input_ids) + [0] * falta)
    return {"input_ids": ids, "labels": alvos, "attention_mask": mascara}


def executar(
    config: FinetuneConfig,
    *,
    tokenizador: Tokenizador,
    treinador: Treinador,
    destino: str | Path,
) -> Manifesto:
    """Roda uma execução da bateria, do manifesto aberto ao encerrado.

    A ordem importa: o dataset é montado e conferido antes de o treinador ser
    chamado, e o manifesto é gravado em disco tanto no sucesso quanto na falha
    — uma tentativa perdida por falta de memória também é informação sobre a
    bateria.

    Raises:
        ValueError: se a invariante I1 não se sustentar no dataset.
        Exception: a falha do treinador é registrada no manifesto e propagada.
    """
    destino = Path(destino)
    pares = dataset_da_configuracao(config)
    verificar_instrucoes_do_catalogo(pares)
    exemplos = preparar_dataset(pares, tokenizador, config.max_seq_length)

    manifesto = iniciar(config, pares=len(pares))
    try:
        resultado = treinador(exemplos, config)
    except Exception as erro:
        manifesto.falhar(f"{type(erro).__name__}: {erro}")
        raise
    else:
        manifesto.concluir(
            adaptador_dir=resultado.adaptador_dir,
            perda_final=resultado.perda_final,
            passos=resultado.passos,
        )
    finally:
        manifesto.to_json(destino / f"{manifesto.run_id}.json")
    return manifesto


def treinador_transformers(
    exemplos: list[ExemploTokenizado],
    config: FinetuneConfig,
    *,
    raiz: str | Path = "runs",
) -> ResultadoTreino:  # pragma: no cover — exige GPU
    """Treinador de verdade, para rodar no Kaggle.

    Importa as dependências pesadas aqui dentro, e não no topo do módulo, para
    que o restante continue carregável e testável em máquina sem GPU.

    ``raiz`` é a pasta onde ficam os pontos de controle e o adaptador. O padrão
    ``runs`` é o que os notebooks usam; o orquestrador passa a pasta do próprio
    experimento, para que cada experimento guarde o que produziu.
    """
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        Trainer, TrainingArguments,
    )

    args_modelo = argumentos_do_modelo(config)
    bnb = args_modelo.pop("quantization_config")
    bnb["bnb_4bit_compute_dtype"] = getattr(torch, bnb["bnb_4bit_compute_dtype"])

    modelo = AutoModelForCausalLM.from_pretrained(
        quantization_config=BitsAndBytesConfig(**bnb), **args_modelo
    )
    modelo = prepare_model_for_kbit_training(modelo)
    modelo = get_peft_model(modelo, LoraConfig(**argumentos_do_adaptador(config)))

    tok = AutoTokenizer.from_pretrained(config.modelo_base.repo_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    dados = Dataset.from_list([
        {"input_ids": e.input_ids, "labels": e.labels} for e in exemplos
    ])

    def collator(lote):
        montado = montar_lote(
            [ExemploTokenizado("", x["input_ids"], x["labels"], 0, 0) for x in lote],
            pad_id=pad_id,
        )
        return {k: torch.tensor(v) for k, v in montado.items()}

    saida = Path(raiz) / config.run_id
    import inspect
    aceitos = set(inspect.signature(TrainingArguments.__init__).parameters)
    args, descartados = ajustar_aos_suportados(
        argumentos_de_treino(config, saida), aceitos
    )
    if descartados:
        print(f"argumentos não suportados nesta versão, descartados: "
              f"{', '.join(sorted(descartados))}")

    treino = Trainer(
        model=modelo,
        args=TrainingArguments(**args),
        train_dataset=dados,
        data_collator=collator,
    )
    historico = treino.train()
    modelo.save_pretrained(saida / "adaptador")
    return ResultadoTreino(
        perda_final=float(historico.training_loss),
        passos=int(historico.global_step),
        adaptador_dir=str(saida / "adaptador"),
    )
