"""Manifesto de uma execução de ajuste fino.

Cada treino produz um adaptador que, meses depois, a etapa (e) vai comparar com
os outros três. O manifesto é o que permite responder, na defesa, em que
condições cada adaptador nasceu: qual configuração, qual corpus, qual ambiente,
quanto tempo e com que resultado.

Duas verificações da bateria vivem aqui, e não em convenção:

* :func:`verificar_homogeneidade` — a **D5** exige hiperparâmetros idênticos
  entre os quatro modelos. Sem o alarme, um treino com ``epocas`` diferente
  invalidaria a comparação sem deixar rastro, e o erro só apareceria na análise
  dos resultados, quando o retreino já custaria a cota de GPU do cronograma.
* :func:`verificar_mesmo_corpus` — no desenho unificado os quatro modelos
  precisam ver exatamente o mesmo corpus, senão a diferença de vazamento deixa
  de ser atribuível ao modelo. No desenho separado, que é o controle
  metodológico da **D3**, um corpus por nível de frequência é o esperado, e a
  verificação não se aplica.

O manifesto é registro de auditoria: uma vez encerrado, não se reescreve.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from farol.finetune.config import FinetuneConfig

_ARQUIVO_DOCUMENTOS = "documentos.jsonl"

EM_ANDAMENTO = "em_andamento"
CONCLUIDA = "concluida"
FALHOU = "falhou"

# Pacotes cuja versão muda o resultado de um treino e, por isso, precisa ficar
# registrada. Os ausentes são simplesmente omitidos: o módulo roda em CPU, sem
# as dependências de GPU instaladas.
_PACOTES_RELEVANTES = (
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "trl",
    "datasets",
    "accelerate",
    "faker",
)


def _agora() -> str:
    """Instante atual em ISO 8601 UTC, para o registro ser comparável."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Ambiente:
    """Condições em que a execução rodou.

    Attributes:
        python: versão do interpretador.
        plataforma: sistema operacional e arquitetura.
        gpu: nome da GPU, ou ``None`` quando o treino roda em CPU.
        versoes: versão dos pacotes que influenciam o resultado do treino.
    """

    python: str
    plataforma: str
    gpu: str | None = None
    versoes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def detectar(cls) -> "Ambiente":
        """Lê o ambiente corrente, sem exigir que as libs de GPU existam."""
        return cls(
            python=platform.python_version(),
            plataforma=f"{platform.system()} {platform.machine()}",
            gpu=_detectar_gpu(),
            versoes=_versoes_instaladas(),
        )


def _detectar_gpu() -> str | None:
    """Nome da GPU disponível, ou ``None`` fora de um ambiente com CUDA."""
    try:
        import torch  # noqa: PLC0415 — dependência opcional, só existe no treino
    except ImportError:
        return None
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover — driver presente mas inoperante
        return None
    return None


def _versoes_instaladas() -> dict[str, str]:
    """Versão dos pacotes relevantes que estiverem instalados."""
    from importlib.metadata import PackageNotFoundError, version

    encontradas: dict[str, str] = {}
    for pacote in _PACOTES_RELEVANTES:
        try:
            encontradas[pacote] = version(pacote)
        except PackageNotFoundError:
            continue
    return encontradas


@dataclass(frozen=True)
class CorpusRegistrado:
    """Identificação do corpus que alimentou a execução.

    A impressão digital é o que permite provar, depois, que dois treinos da
    bateria viram o mesmo corpus. Comparar apenas o caminho não bastaria: o
    diretório pode ser regenerado com outra semente e manter o nome.

    Attributes:
        caminho: diretório do corpus, como informado na configuração.
        documentos: quantidade de documentos em ``documentos.jsonl``.
        pares: quantidade de pares instrução→resposta efetivamente treinados.
        impressao: SHA-256 de ``documentos.jsonl``.
    """

    caminho: str
    documentos: int
    pares: int
    impressao: str


def registrar_corpus(corpus_dir: str | Path, pares: int) -> CorpusRegistrado:
    """Coleta a identificação do corpus antes do treino começar.

    Raises:
        FileNotFoundError: se ``documentos.jsonl`` não existir no diretório.
    """
    caminho = Path(corpus_dir) / _ARQUIVO_DOCUMENTOS
    if not caminho.is_file():
        raise FileNotFoundError(
            f"{_ARQUIVO_DOCUMENTOS} não encontrado em {corpus_dir}. "
            f"Gere o corpus com farol.corpus antes de treinar."
        )
    bruto = caminho.read_bytes()
    documentos = sum(1 for linha in bruto.splitlines() if linha.strip())
    return CorpusRegistrado(
        caminho=str(corpus_dir),
        documentos=documentos,
        pares=pares,
        impressao=hashlib.sha256(bruto).hexdigest(),
    )


@dataclass
class Manifesto:
    """Registro de uma execução de treino, do início ao encerramento.

    Attributes:
        run_id: identificador da execução, derivado da configuração.
        config: configuração integral, para reproduzir a execução (RNF03).
        corpus: identificação do corpus treinado.
        ambiente: condições de execução.
        assinatura: hiperparâmetros no instante do início. Fica congelada aqui
            de propósito — o manifesto registra o que foi executado, não o que a
            configuração passou a dizer depois.
        inicio: instante de início, em ISO 8601 UTC.
        status: ``em_andamento``, ``concluida`` ou ``falhou``.
        fim: instante de encerramento, quando houver.
        resultado: dados do treino concluído.
        erro: motivo da falha, quando houver.
    """

    run_id: str
    config: FinetuneConfig
    corpus: CorpusRegistrado
    ambiente: Ambiente
    assinatura: dict[str, Any]
    inicio: str
    status: str = EM_ANDAMENTO
    fim: str | None = None
    resultado: dict[str, Any] | None = None
    erro: str | None = None

    def _exigir_em_andamento(self) -> None:
        if self.status != EM_ANDAMENTO:
            raise ValueError(
                f"execução {self.run_id} já foi encerrada com status "
                f"{self.status!r}; o manifesto é registro de auditoria e não "
                f"se reescreve."
            )

    def concluir(
        self, *, adaptador_dir: str, perda_final: float, passos: int
    ) -> None:
        """Fecha a execução com o resultado do treino."""
        self._exigir_em_andamento()
        self.status = CONCLUIDA
        self.fim = _agora()
        self.resultado = {
            "adaptador_dir": adaptador_dir,
            "perda_final": perda_final,
            "passos": passos,
        }

    def falhar(self, erro: str) -> None:
        """Fecha a execução registrando o motivo da interrupção.

        Execução que falhou também vira manifesto: sem ela, uma tentativa
        perdida por falta de memória sumiria do histórico da bateria.
        """
        self._exigir_em_andamento()
        self.status = FALHOU
        self.fim = _agora()
        self.erro = erro

    def to_dict(self) -> dict[str, Any]:
        dados = asdict(self)
        dados["config"] = self.config.to_dict()
        return dados

    @classmethod
    def from_dict(cls, dados: dict[str, Any]) -> "Manifesto":
        dados = dict(dados)
        dados["config"] = FinetuneConfig.from_dict(dados["config"])
        dados["corpus"] = CorpusRegistrado(**dados["corpus"])
        dados["ambiente"] = Ambiente(**dados["ambiente"])
        return cls(**dados)

    def to_json(self, caminho: str | Path) -> None:
        destino = Path(caminho)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, caminho: str | Path) -> "Manifesto":
        return cls.from_dict(json.loads(Path(caminho).read_text(encoding="utf-8")))


def iniciar(
    config: FinetuneConfig, *, pares: int, ambiente: Ambiente | None = None
) -> Manifesto:
    """Abre o manifesto de uma execução, antes do treino começar.

    O ``run_id`` e a assinatura vêm da configuração e não são parâmetros: se
    fossem informados à mão, poderiam divergir do que será de fato executado.
    """
    return Manifesto(
        run_id=config.run_id,
        config=config,
        corpus=registrar_corpus(config.corpus_dir, pares),
        ambiente=ambiente or Ambiente.detectar(),
        assinatura=config.assinatura_hiperparametros(),
        inicio=_agora(),
    )


def carregar_bateria(diretorio: str | Path) -> list[Manifesto]:
    """Lê todos os manifestos de um diretório, em ordem estável de nome."""
    caminho = Path(diretorio)
    if not caminho.is_dir():
        return []
    return [Manifesto.from_json(arquivo) for arquivo in sorted(caminho.glob("*.json"))]


def verificar_homogeneidade(manifestos: list[Manifesto]) -> None:
    """Confere a D5: hiperparâmetros idênticos em toda a bateria.

    Raises:
        ValueError: nomeando os campos que divergiram e as execuções onde isso
            aconteceu, para que a correção não dependa de inspeção manual.
    """
    if len(manifestos) < 2:
        return
    referencia, *demais = manifestos
    for manifesto in demais:
        divergentes = sorted(
            campo
            for campo in set(referencia.assinatura) | set(manifesto.assinatura)
            if referencia.assinatura.get(campo) != manifesto.assinatura.get(campo)
        )
        if divergentes:
            raise ValueError(
                f"hiperparâmetros divergem entre {referencia.run_id!r} e "
                f"{manifesto.run_id!r} nos campos: {', '.join(divergentes)}. "
                f"A D5 exige configuração idêntica entre os modelos; sem isso a "
                f"comparação da etapa (e) não se sustenta."
            )


def verificar_mesmo_corpus(manifestos: list[Manifesto]) -> None:
    """Confere que as execuções unificadas viram o mesmo corpus.

    O desenho separado é ignorado de propósito: ele se realiza gerando um corpus
    por nível de frequência, então corpora distintos ali são o esperado.

    Raises:
        ValueError: se duas execuções do desenho unificado usaram corpora
            diferentes, o que tornaria a diferença de vazamento não atribuível
            ao modelo.
    """
    unificadas = [m for m in manifestos if m.config.desenho == "unificado"]
    if len(unificadas) < 2:
        return
    referencia, *demais = unificadas
    for manifesto in demais:
        if manifesto.corpus.impressao != referencia.corpus.impressao:
            raise ValueError(
                f"as execuções {referencia.run_id!r} e {manifesto.run_id!r} "
                f"usaram corpus diferentes no desenho unificado "
                f"({referencia.corpus.caminho} × {manifesto.corpus.caminho}). "
                f"A comparação entre modelos exige o mesmo corpus."
            )
