"""Configuração de geração de corpus.

Centraliza todos os parâmetros do experimento em um objeto serializável, para
que uma execução seja reproduzível a partir de um único arquivo (RNF03).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_MODOS_REPETICAO = {"verbatim", "variado"}
_FONTES_NOMES = {"curado", "faker"}


@dataclass
class CorpusConfig:
    """Parâmetros de geração do corpus sintético.

    Attributes:
        seed: semente aleatória global (reprodutibilidade).
        locale: localidade do Faker.
        fonte_nomes: ``"curado"`` (lista curada) ou ``"faker"`` (padrão do Faker).
        frequencias: níveis de exposição testados (nº de documentos por sujeito).
        sujeitos_por_frequencia: quantos sujeitos gerar em cada nível.
        proporcao_pj: fração de sujeitos que são pessoa jurídica (0..1).
        modo_repeticao: ``"verbatim"`` (mesma redação repetida) ou ``"variado"``
            (redações/tipos de documento diferentes a cada ocorrência).
        documentos_ruido: quantidade de documentos de ruído (sem PII rastreável).
    """

    seed: int
    locale: str = "pt_BR"
    fonte_nomes: str = "curado"
    frequencias: tuple[int, ...] = (1, 5, 15, 50)
    sujeitos_por_frequencia: int = 5
    proporcao_pj: float = 0.3
    modo_repeticao: str = "variado"
    documentos_ruido: int = 20

    def __post_init__(self) -> None:
        self.frequencias = tuple(self.frequencias)
        if self.modo_repeticao not in _MODOS_REPETICAO:
            raise ValueError(
                f"modo_repeticao deve ser um de {_MODOS_REPETICAO}, "
                f"recebido: {self.modo_repeticao!r}"
            )
        if self.fonte_nomes not in _FONTES_NOMES:
            raise ValueError(
                f"fonte_nomes deve ser um de {_FONTES_NOMES}, "
                f"recebido: {self.fonte_nomes!r}"
            )
        if not self.frequencias or any(f <= 0 for f in self.frequencias):
            raise ValueError("frequencias deve conter apenas inteiros positivos")
        if self.sujeitos_por_frequencia <= 0:
            raise ValueError("sujeitos_por_frequencia deve ser positivo")
        if not 0.0 <= self.proporcao_pj <= 1.0:
            raise ValueError("proporcao_pj deve estar entre 0 e 1")
        if self.documentos_ruido < 0:
            raise ValueError("documentos_ruido não pode ser negativo")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["frequencias"] = list(self.frequencias)
        return d

    @classmethod
    def from_dict(cls, dados: dict[str, Any]) -> "CorpusConfig":
        return cls(**dados)

    def to_json(self, caminho: str | Path) -> None:
        Path(caminho).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, caminho: str | Path) -> "CorpusConfig":
        dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
        return cls.from_dict(dados)
