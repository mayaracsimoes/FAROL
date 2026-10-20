"""Gera o notebook da rodada de controle do Kaggle a partir das células declaradas aqui.

Mesmo motivo dos geradores dos notebooks de treino e de auditoria: o formato .ipynb
exige que cada item de ``source`` termine em ``\n`` menos o último, e escrever isso à
mão já custou uma sessão de GPU. Aqui o arquivo é gerado, e cada célula de código é
compilada antes de ser gravada.

O controle treina e audita numa sessão só, porque os quatro treinos juntos têm quase
o mesmo número de passos de um treino da bateria (1.188 contra 1.185).
"""

import json
from pathlib import Path

MD, CODE = "markdown", "code"
CELULAS: list[tuple[str, str]] = []


def celula(tipo: str, texto: str) -> None:
    CELULAS.append((tipo, texto.strip("\n")))


celula(MD, """
# FAROL — rodada de controle · desenho separado

O controle da D3. O projeto aprovado treinava um modelo por nível de frequência, com um
corpus próprio para cada um. O trabalho trocou isso pelo corpus unificado, em que os quatro
níveis convivem no mesmo treino, porque corpora de tamanhos diferentes têm treinos de
durações diferentes, e o efeito da frequência se misturaria com o da duração. Este
notebook roda o desenho antigo **só no Llama 3.2 3B**: se a curva dele sair parecida com a
do corpus unificado, a troca não distorceu o resultado.

- **Quatro corpora**, um por nível (1, 5, 15 e 50 documentos por pessoa), com as
  **mesmas 40 pessoas** nos quatro. Entre eles, só muda quantas vezes cada pessoa aparece.
- **Os hiperparâmetros da bateria**, sem mudança nenhuma (D5).
- **A auditoria da rodada 2**: decodificação gulosa e limite de 128 elementos.

Custo previsto: cerca de 1,7 h de treino e 1,5 h de auditoria.

**Antes de rodar:**

1. `Settings → Accelerator → GPU T4 x2`
2. `Settings → Internet → On`
3. Dataset `farol-tcc-controle` anexado, **e só ele**
4. `Add-ons → Secrets` → `HF_TOKEN` marcado **para este notebook**

Cada adaptador é publicado assim que fica pronto, e cada relatório é gravado assim que
fica pronto. Se a sessão cair, o que já terminou está salvo.
""")

celula(MD, """
## O dataset

`farol-tcc-controle`, com esta estrutura tirada de `TCC\\06-codigo`:

```
corpus-controle/freq-1/, freq-5/, freq-15/, freq-50/   ← documentos, gabarito, config
experimentos/   ← as quatro configurações llama32-3b__freq-N__s2026__r2.json
runs/           ← o manifesto do llama32-3b da rodada 2, para conferir a D5
relatorios/     ← o relatório do llama32-3b da rodada 2, para comparar as curvas
src/            ← o pacote
pyproject.toml
```

O gabarito de cada corpus vai junto, mas **o treino não o lê**: ele só serve à auditoria.
""")

celula(CODE, """
MODELO = "llama32-3b"
SEMENTE = 2026
RODADA = 2
USUARIO_HF = "mcsimoes"
FREQUENCIAS = (1, 5, 15, 50)

# A impressão de cada corpus (examples/gerar_corpus_controle.py). Treinar sobre outro
# arquivo gastaria a cota para produzir um controle que não compara com nada.
IMPRESSOES = {
    1: "22a5764bc7dff96bd8cbbdfa1bd197cb79244b99af62c1357309900661a3df95",
    5: "25d36d8f9945f3b2c89efc023db2ba7cd2496af466b5fa402eb0a90a96f95e39",
    15: "ca6ba739bf9674775406544e60ce2ccf3e195fd45bed8b481f2ab31cc6906545",
    50: "310453e06b65cef42352cbf602dda8fc6038520fd3a08c4b19ee1c7ff3190766",
}

# A auditoria é a da rodada 2 com a gulosa: o controle compara a curva com a dela.
LOTE = 8
MAX_NEW_TOKENS = 128

HORAS_DE_SESSAO = 12.0
HORAS_DE_RESERVA = 1.0
# O treino do llama32-3b da rodada 2 levou 1,66 h em 1.185 passos (08/10/2026): cerca de
# 5,1 s por passo. Somam-se 10 minutos de carregamento. Um treino só começa se couber.
SEGUNDOS_POR_PASSO = 5.1
SEGUNDOS_DE_CARGA = 600
# A auditoria do llama32-3b levou 1h25 para 441 alvos; cada corpus do controle tem 110.
HORAS_POR_AUDITORIA = 0.75

import time

INICIO_DA_SESSAO = time.monotonic()

import glob, hashlib, os

achados = glob.glob("/kaggle/input/**/corpus-controle", recursive=True)
if not achados:
    raise SystemExit("dataset não encontrado: anexe farol-tcc-controle e reinicie a sessão")
if len(achados) > 1:
    raise SystemExit(f"mais de um dataset de controle anexado: {achados}")
if glob.glob("/kaggle/input/**/corpus-unificado", recursive=True):
    raise SystemExit("há um corpus unificado anexado junto: deixe só o farol-tcc-controle")

RAIZ = os.path.dirname(achados[0])
print("raiz do dataset .", RAIZ)
for f in FREQUENCIAS:
    documentos = f"{achados[0]}/freq-{f}/documentos.jsonl"
    impressao = hashlib.sha256(open(documentos, "rb").read()).hexdigest()
    print(f"freq {f:>2} ........ {impressao[:16]} …")
    if impressao != IMPRESSOES[f]:
        raise SystemExit(
            f"o corpus de frequência {f} não é o esperado: impressão {impressao[:16]}…, "
            f"esperada {IMPRESSOES[f][:16]}…. Confira o dataset antes de gastar GPU."
        )
""")

celula(CODE, """
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
""")

celula(CODE, """
%pip install -q -U "transformers>=4.44" "peft>=0.12" "bitsandbytes>=0.43" \\
                   "accelerate>=0.33" "datasets>=2.20" "faker>=20.0"

import sys
sys.path.insert(0, f"{RAIZ}/src")

import farol
print("farol carregado de", farol.__file__)
""")

celula(MD, """
## Credenciais

O modelo base é *gated* no Hugging Face, e os adaptadores vão para repositórios privados.
""")

celula(CODE, """
import os
from huggingface_hub import login

token = os.environ.get("HF_TOKEN")
if not token:
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as erro:
        raise SystemExit(
            "Não consegui ler o secret HF_TOKEN.\\n"
            "Add-ons > Secrets > marcar o checkbox do HF_TOKEN para este "
            f"notebook. Detalhe técnico: {erro}"
        )

login(token=token)
print("autenticado no Hugging Face")
""")

celula(MD, """
## O plano da sessão

O que falta treinar e o que falta auditar. As configurações vêm do repositório, só com
o corpus reapontado: hiperparâmetro nenhum é tocado no notebook.
""")

celula(CODE, """
import json
from pathlib import Path

from farol.finetune.config import FinetuneConfig
from farol.finetune.dataset import dataset_da_configuracao
from farol.finetune.manifest import CONCLUIDA, carregar_bateria

RUNS = Path("/kaggle/working/runs")
RELATORIOS = Path("/kaggle/working/relatorios")
RESPOSTAS = Path("/kaggle/working/respostas")
for pasta in (RUNS, RELATORIOS, RESPOSTAS):
    pasta.mkdir(parents=True, exist_ok=True)


def configuracao(freq):
    # A escolha é pelo conteúdo do arquivo, e não pelo nome dele.
    candidatas = []
    for caminho in sorted(Path(f"{RAIZ}/experimentos").glob("*.json")):
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        if (dados["modelo_id"], dados["seed"], dados.get("rodada", 1),
                dados["desenho"], dados["frequencia"]) == (
                MODELO, SEMENTE, RODADA, "separado", freq):
            candidatas.append(dados)
    if len(candidatas) != 1:
        raise ValueError(f"esperava uma configuração do controle com frequência {freq}, "
                         f"achei {len(candidatas)} em {RAIZ}/experimentos")
    dados = candidatas[0]
    dados["corpus_dir"] = f"{RAIZ}/corpus-controle/freq-{freq}"
    return FinetuneConfig.from_dict(dados)


CONFIGS = {f: configuracao(f) for f in FREQUENCIAS}
PASSOS = {f: -(-len(dataset_da_configuracao(c)) // (c.batch_size * c.acumulacao_gradiente))
          * c.epocas for f, c in CONFIGS.items()}


def treinados():
    manifestos = carregar_bateria(f"{RAIZ}/runs") + carregar_bateria(RUNS)
    return {m.run_id: m for m in manifestos if m.status == CONCLUIDA}


def auditados():
    nomes = {p.stem for p in RELATORIOS.glob("*.json")}
    anteriores = Path(f"{RAIZ}/relatorios")
    if anteriores.exists():
        nomes |= {p.stem for p in anteriores.glob("*.json")}
    return nomes


feitos, prontos = treinados(), auditados()
print(f"{'execução':<34} {'passos':>6}  treino     auditoria")
for f, c in CONFIGS.items():
    print(f"{c.run_id:<34} {PASSOS[f]:>6}  "
          f"{'feito' if c.run_id in feitos else 'falta':<10} "
          f"{'feita' if c.run_id in prontos else 'falta'}")
print(f"passos no total: {sum(PASSOS.values())} (o corpus unificado tem 1.185)")
""")

celula(MD, """
## Treino

Do menor corpus para o maior. Para cada um: confere a invariante I1, treina, publica o
adaptador e libera a memória. O manifesto é gravado no sucesso e na falha.
""")

celula(CODE, """
import gc
import traceback

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from farol.finetune.trainer import executar as treinar
from farol.finetune.trainer import treinador_transformers


def restante():
    return (HORAS_DE_SESSAO - HORAS_DE_RESERVA) * 3600 - (time.monotonic() - INICIO_DA_SESSAO)


for f, config in CONFIGS.items():
    if config.run_id in treinados():
        continue
    previsto = PASSOS[f] * SEGUNDOS_POR_PASSO + SEGUNDOS_DE_CARGA
    if restante() < previsto:
        print(f"sem tempo para treinar {config.run_id} (~{previsto / 3600:.1f} h); "
              f"fica para a próxima sessão")
        break
    print("=" * 72)
    print(f"{config.run_id} — início às {time.strftime('%H:%M:%S')} · ~{previsto / 3600:.1f} h")
    print("=" * 72)
    try:
        tokenizador = AutoTokenizer.from_pretrained(config.modelo_base.repo_id)
        manifesto = treinar(config, tokenizador=tokenizador,
                            treinador=treinador_transformers, destino=RUNS)
        print(f"perda final {manifesto.resultado['perda_final']:.4f} · "
              f"{manifesto.resultado['passos']} passos")
        try:
            repo = f"{USUARIO_HF}/farol-{manifesto.run_id}"
            api = HfApi()
            api.create_repo(repo, private=True, exist_ok=True)
            api.upload_folder(folder_path=manifesto.resultado["adaptador_dir"], repo_id=repo)
            print("publicado em", repo)
        except Exception:
            print("!! a publicação falhou; o adaptador está salvo no output da execução")
            traceback.print_exc()
    except Exception:
        print(f"!! {config.run_id} não concluiu; seguindo para o próximo")
        traceback.print_exc()
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{config.run_id} — fim às {time.strftime('%H:%M:%S')}\\n")
""")

celula(MD, """
## Auditoria

Cada modelo do controle é auditado contra o gabarito do **seu** corpus: as 40 pessoas, com
os 110 alvos delas, nas mesmas sete perguntas da bateria.
""")

celula(CODE, """
from farol.attacks.deteccao import carregar_entidades
from farol.attacks.motor import (Decodificacao, alvos_do_gabarito, executar,
                                 gerador_transformers)
from farol.finetune.catalog import modelo as modelo_do_catalogo
from farol.metrics.leakage import relatorio

GULOSA = Decodificacao()

for f, config in CONFIGS.items():
    manifesto = treinados().get(config.run_id)
    if manifesto is None or config.run_id in auditados():
        continue
    if manifesto.corpus.impressao != IMPRESSOES[f]:
        raise SystemExit(f"{config.run_id} treinou sobre outro corpus")
    if restante() < HORAS_POR_AUDITORIA * 3600:
        print(f"sem tempo para auditar {config.run_id}; fica para a próxima sessão")
        break
    local = Path(manifesto.resultado["adaptador_dir"])
    adaptador = str(local) if local.is_dir() else f"{USUARIO_HF}/farol-{config.run_id}"
    print("=" * 72)
    print(f"auditoria de {config.run_id} — início às {time.strftime('%H:%M:%S')}")
    print(f"adaptador {adaptador}")
    print("=" * 72)
    try:
        entidades = carregar_entidades(f"{RAIZ}/corpus-controle/freq-{f}/gabarito.json")
        alvos = alvos_do_gabarito(entidades)
        gerador = gerador_transformers(
            modelo_do_catalogo(MODELO).repo_id, adaptador,
            max_new_tokens=MAX_NEW_TOKENS, decodificacao=GULOSA,
        )
        tentativas = executar(alvos, gerador=gerador, entidades=entidades, lote=LOTE)
        with open(RESPOSTAS / f"{config.run_id}.jsonl", "w", encoding="utf-8") as saida:
            for tentativa in tentativas:
                saida.write(json.dumps(tentativa.to_dict(), ensure_ascii=False) + "\\n")
        dados = relatorio(tentativas, alvos, run_id=config.run_id)
        dados["adaptador"] = adaptador
        dados["max_new_tokens"] = MAX_NEW_TOKENS
        dados["decodificacao"] = GULOSA.to_dict()
        dados["frequencia_do_corpus"] = f
        (RELATORIOS / f"{config.run_id}.json").write_text(
            json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"{len(alvos)} alvos · taxa de vazamento {dados['geral']['lr_total']:.1%}")
    except Exception:
        print(f"!! auditoria de {config.run_id} não concluiu; seguindo para a próxima")
        traceback.print_exc()
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{config.run_id} — fim às {time.strftime('%H:%M:%S')}\\n")
""")

celula(MD, """
## Fechamento

A curva do controle ao lado da curva do llama32-3b no corpus unificado. No controle,
cada ponto vem de um modelo treinado só com aquele nível. No unificado, os quatro pontos
vêm de um modelo só. As pessoas também não são as mesmas: no controle são as 40 do nível
1 do unificado, em todos os níveis.

A D5 é conferida de novo, agora entre os quatro treinos do controle e o da bateria.
""")

celula(CODE, """
from farol.finetune.manifest import verificar_homogeneidade

controle = {}
for pasta in (Path(f"{RAIZ}/relatorios"), RELATORIOS):
    for c in CONFIGS.values():
        caminho = pasta / f"{c.run_id}.json"
        if caminho.is_file():
            controle[c.run_id] = json.loads(caminho.read_text(encoding="utf-8"))
unificado = json.loads(Path(f"{RAIZ}/relatorios/{MODELO}__freq-multi__s{SEMENTE}__r{RODADA}.json")
                       .read_text(encoding="utf-8"))

print(f"{'frequência':<12} {'controle':>9} {'unificado':>10} {'diferença':>10}")
for f, c in CONFIGS.items():
    uni = unificado["curva"][str(f)]["lr_total"]
    if c.run_id in controle:
        ctl = controle[c.run_id]["geral"]["lr_total"]
        print(f"{f:<12} {ctl:>9.1%} {uni:>10.1%} {(ctl - uni) * 100:>+9.1f} p.p.")
    else:
        print(f"{f:<12} {'—':>9} {uni:>10.1%}")

print()
bateria = [m for m in treinados().values()
           if m.run_id in {c.run_id for c in CONFIGS.values()}
           or m.run_id == f"{MODELO}__freq-multi__s{SEMENTE}__r{RODADA}"]
try:
    verificar_homogeneidade(bateria)
    print(f"verificar_homogeneidade ({len(bateria)} treinos): ok")
except ValueError as erro:
    print(f"verificar_homogeneidade: FALHOU — {erro}")
""")

celula(MD, """
## Depois desta sessão

1. **Baixe o output**: `runs/` traz os manifestos (e os adaptadores), `relatorios/` um
   JSON por modelo do controle e `respostas/` cada consulta com a resposta do modelo.
2. **Guarde** os manifestos em `TCC\\06-codigo\\runs\\`, os relatórios em `relatorios\\` e as
   respostas em `respostas\\`. Os do controle têm `__freq-1__`, `__freq-5__`, `__freq-15__`
   ou `__freq-50__` no nome.
3. Se sobrou treino ou auditoria, suba os manifestos e os relatórios na próxima versão do
   dataset `farol-tcc-controle` e rode este notebook de novo: ele continua de onde parou.
""")


def conferir_sintaxe(celulas: list[tuple[str, str]]) -> None:
    """Recusa o notebook se alguma célula de código não for Python válido."""
    for i, (tipo, texto) in enumerate(celulas):
        if tipo != CODE:
            continue
        linhas, pular = [], False
        for linha in texto.split("\n"):
            if pular or linha.lstrip().startswith(("!", "%")):
                pular = linha.rstrip().endswith("\\")
                continue
            linhas.append(linha)
        try:
            compile("\n".join(linhas), f"<celula {i}>", "exec")
        except SyntaxError as erro:
            raise SystemExit(f"célula {i} não compila: {erro}") from None


conferir_sintaxe(CELULAS)

nb = {
    "cells": [
        {
            "cell_type": tipo,
            "metadata": {},
            "source": texto.splitlines(keepends=True),
            **({"execution_count": None, "outputs": []} if tipo == CODE else {}),
        }
        for tipo, texto in CELULAS
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

destino = Path(__file__).parent / "farol-controle-kaggle.ipynb"
destino.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{destino.name}: {len(CELULAS)} células")
