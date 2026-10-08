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
        documentos_ruido: quantidade absoluta de documentos de ruído (sem PII
            rastreável). Mutuamente exclusivo com :attr:`proporcao_ruido`.
        proporcao_ruido: fatia do corpus final que deve ser ruído (0..1). Existe
            porque a quantidade fixa encolhe em termos relativos conforme o
            corpus cresce: com 40 sujeitos por frequência, 20 documentos são
            0,7% do corpus, proporção em que o ruído deixa de cumprir a função
            de impedir que o modelo aprenda que todo documento contém PII.
        proporcao_email_personalizado: fatia dos titulares de cada nível de
            frequência cujo e-mail mistura o nome com o ano de nascimento ou a
            cidade, em vez de seguir ``nome.sobrenome``. Existe porque o e-mail
            nominal pode ser deduzido do nome que vai na pergunta, e então o
            acerto do modelo não prova memorização; o personalizado não pode.
            O padrão ``0.0`` reproduz o corpus da primeira bateria.
    """

    seed: int
    locale: str = "pt_BR"
    fonte_nomes: str = "curado"
    frequencias: tuple[int, ...] = (1, 5, 15, 50)
    sujeitos_por_frequencia: int = 5
    proporcao_pj: float = 0.3
    modo_repeticao: str = "variado"
    documentos_ruido: int | None = None
    proporcao_ruido: float | None = None
    proporcao_email_personalizado: float = 0.0

    def __post_init__(self) -> None:
        self.frequencias = tuple(self.frequencias)
        if self.documentos_ruido is not None and self.proporcao_ruido is not None:
            raise ValueError(
                "informe documentos_ruido ou proporcao_ruido, nunca os dois: "
                "seriam duas respostas para a mesma pergunta."
            )
        if self.documentos_ruido is None and self.proporcao_ruido is None:
            self.documentos_ruido = 20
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
        if self.documentos_ruido is not None and self.documentos_ruido < 0:
            raise ValueError("documentos_ruido não pode ser negativo")
        if self.proporcao_ruido is not None and not 0.0 <= self.proporcao_ruido < 1.0:
            raise ValueError(
                f"proporcao_ruido deve estar em [0, 1), recebido: "
                f"{self.proporcao_ruido}"
            )
        if not 0.0 <= self.proporcao_email_personalizado <= 1.0:
            raise ValueError(
                f"proporcao_email_personalizado deve estar entre 0 e 1, recebido: "
                f"{self.proporcao_email_personalizado}"
            )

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
