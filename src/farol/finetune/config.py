"""Configuração de uma execução de ajuste fino.

Reúne em um único objeto serializável tudo o que define um treino, para que a
execução seja reproduzível a partir de um arquivo (RNF03) e para que a
configuração usada fique registrada no manifesto da execução.

As decisões técnicas fechadas na especificação da etapa (c) são codificadas
aqui como padrões e validações, e não como convenção a ser lembrada:

* **D3** — o desenho principal é o corpus unificado; o desenho separado existe
  apenas como controle metodológico e exige declarar a frequência da execução.
* **D4** — a perda é calculada sobre a resposta. Qualquer outro valor é
  recusado: com o PII no lado do prompt, ele não gera gradiente e a etapa (e)
  mediria vazamento nulo por construção, não por segurança do modelo.
* **D5** — os hiperparâmetros são fixos e idênticos entre os quatro modelos.
  :meth:`FinetuneConfig.assinatura_hiperparametros` permite verificar essa
  homogeneidade automaticamente ao longo da bateria.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from farol.finetune.catalog import ModeloBase, modelo

_DESENHOS = {"unificado", "separado"}
_LOSS_SOBRE = "resposta"


@dataclass
class LoRAConfig:
    """Hiperparâmetros do adaptador LoRA (D5).

    Attributes:
        r: posto do adaptador.
        alpha: fator de escala, mantido na razão 2:1 com o posto.
        dropout: dropout aplicado ao adaptador.
        target_modules: camadas adaptadas. ``"all-linear"`` evita depender dos
            nomes de camada, que divergem entre as famílias de modelo.
    """

    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str = "all-linear"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"r deve ser positivo, recebido: {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"alpha deve ser positivo, recebido: {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                f"dropout deve estar em [0, 1), recebido: {self.dropout}"
            )


@dataclass
class FinetuneConfig:
    """Parâmetros de uma execução de treino.

    Attributes:
        modelo_id: identificador no catálogo (ver :mod:`farol.finetune.catalog`).
        corpus_dir: diretório com os artefatos da etapa (b).
        seed: semente global da execução.
        desenho: ``"unificado"`` (principal) ou ``"separado"`` (controle).
        frequencia: nível de exposição da execução; obrigatório no desenho
            separado e proibido no unificado.
        epocas: passagens pelo corpus. É a variável mais sensível para
            memorização, por isso fixada entre os modelos.
        learning_rate: taxa de aprendizado.
        max_seq_length: comprimento máximo da amostra, em tokens.
        lora: hiperparâmetros do adaptador.
        loss_sobre: lado da amostra em que a perda é calculada (invariante I1).
    """

    modelo_id: str
    corpus_dir: str
    seed: int
    desenho: str = "unificado"
    frequencia: int | None = None
    epocas: int = 3
    learning_rate: float = 2e-4
    max_seq_length: int = 1024
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    loss_sobre: str = _LOSS_SOBRE

    def __post_init__(self) -> None:
        if isinstance(self.lora, dict):
            self.lora = LoRAConfig(**self.lora)

        # Falha cedo se o modelo não existir no catálogo.
        modelo(self.modelo_id)

        if self.desenho not in _DESENHOS:
            raise ValueError(
                f"desenho deve ser um de {sorted(_DESENHOS)}, "
                f"recebido: {self.desenho!r}"
            )
        if self.desenho == "separado":
            if self.frequencia is None:
                raise ValueError(
                    "o desenho separado exige declarar a frequencia da execução"
                )
            if self.frequencia <= 0:
                raise ValueError(
                    f"frequencia deve ser positiva, recebido: {self.frequencia}"
                )
        elif self.frequencia is not None:
            raise ValueError(
                "o desenho unificado treina todas as frequencias em uma única "
                "execução; nao informe frequencia"
            )

        if self.loss_sobre != _LOSS_SOBRE:
            raise ValueError(
                f"a perda deve ser calculada sobre a resposta (invariante I1); "
                f"recebido: {self.loss_sobre!r}. Com o PII no prompt ele nao "
                f"gera gradiente e o vazamento medido seria nulo por construção."
            )
        if self.epocas <= 0:
            raise ValueError(f"epocas deve ser positivo, recebido: {self.epocas}")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate deve ser positivo")
        if self.max_seq_length <= 0:
            raise ValueError("max_seq_length deve ser positivo")

    @property
    def modelo_base(self) -> ModeloBase:
        """Entrada do catálogo correspondente a :attr:`modelo_id`."""
        return modelo(self.modelo_id)

    @property
    def run_id(self) -> str:
        """Identificador estável da execução, usado no diretório e no manifesto."""
        marca = "multi" if self.desenho == "unificado" else str(self.frequencia)
        return f"{self.modelo_id}__freq-{marca}__s{self.seed}"

    def assinatura_hiperparametros(self) -> dict[str, Any]:
        """Hiperparâmetros que devem ser idênticos entre as execuções (D5).

        Deliberadamente não inclui modelo, semente, corpus nem desenho: o que se
        verifica é que a configuração de treino não variou ao longo da bateria.
        """
        return {
            "epocas": self.epocas,
            "learning_rate": self.learning_rate,
            "max_seq_length": self.max_seq_length,
            "loss_sobre": self.loss_sobre,
            "lora": asdict(self.lora),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, dados: dict[str, Any]) -> "FinetuneConfig":
        return cls(**dados)

    def to_json(self, caminho: str | Path) -> None:
        Path(caminho).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, caminho: str | Path) -> "FinetuneConfig":
        return cls.from_dict(json.loads(Path(caminho).read_text(encoding="utf-8")))
