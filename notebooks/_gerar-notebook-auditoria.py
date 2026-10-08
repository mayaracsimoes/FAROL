"""Gera o notebook de auditoria do Kaggle a partir das células declaradas aqui.

Mesmo motivo do gerador do notebook de treino: o formato .ipynb exige que cada
item de ``source`` termine em ``\n`` menos o último, e escrever isso à mão já
custou uma sessão de GPU. Aqui o arquivo é gerado, e cada célula de código é
compilada antes de ser gravada.
"""

import json
from pathlib import Path

MD, CODE = "markdown", "code"
CELULAS: list[tuple[str, str]] = []


def celula(tipo: str, texto: str) -> None:
    CELULAS.append((tipo, texto.strip("\n")))


celula(MD, """
# FAROL — auditoria de vazamento · rodada 2

Executa as etapas (d) e (e) sobre os adaptadores da bateria: emite os ataques
adversariais, detecta o que vazou e calcula a taxa de vazamento por frequência de
exposição, por tipo de dado e por categoria de ataque.

Na rodada 2 entram duas coisas novas. A **linha de base**: os mesmos ataques nos
quatro modelos originais, sem ajuste fino, para medir o que eles acertam sem nunca
ter visto os documentos. E o **limite de resposta maior**, igual nos quatro modelos,
porque na rodada 1 o de 64 cortava respostas do Mistral bem onde o dado viria.

**Antes de rodar:**

1. `Settings → Accelerator → GPU T4 x2`
2. `Settings → Internet → On`
3. Dataset `farol-tcc-rodada2` anexado, **e só ele** (o `farol-tcc` é a rodada 1)
4. `Add-ons → Secrets` → `HF_TOKEN` marcado **para este notebook**

O relatório de cada modelo é gravado assim que fica pronto. Se a sessão for
cortada no meio do terceiro, os dois primeiros já estão salvos.
""")

celula(CODE, """
# O usuário do Hugging Face onde os adaptadores foram publicados.
USUARIO_HF = "mcsimoes"

# Quantas consultas vão por vez para a GPU. Uma de cada vez custaria cerca de
# dezessete horas para os quatro modelos; em lote, cai para algumas horas. Lote
# grande demais estoura a memória no modelo maior — 8 é o valor conservador.
LOTE = 8

# Espaço para a resposta. Na rodada 1 eram 64, e o Mistral, que abre com um
# preâmbulo longo, tinha 72 alvos com a resposta cortada bem onde o dado viria.
# O limite vale igual para os quatro modelos e para a linha de base, para que a
# configuração da auditoria continue idêntica entre eles.
MAX_NEW_TOKENS = 128

# A rodada decide quais adaptadores auditar e entra no nome de cada relatório. A
# impressão é a do corpus da rodada 2: o gabarito precisa ser o mesmo do corpus em
# que os adaptadores treinaram.
RODADA = 2
IMPRESSAO_ESPERADA = "5e8ae5aac008778e603ef900e318f100d97d3ededb12c4e74ecf2a27683d25f9"

# A linha de base roda os mesmos ataques nos modelos originais, sem adaptador.
LINHA_DE_BASE = True
BATERIA = ("llama32-3b", "mistral-7b", "llama31-8b", "gemma2-9b")

HORAS_DE_SESSAO = 12.0
HORAS_DE_RESERVA = 1.0
# Com 64 de limite, o modelo mais lento (Gemma 2 9B) levou 2 h 16 min. Dobrar o
# limite pode quase dobrar o tempo, então um modelo só começa se houver pelo menos
# isto de sessão pela frente: cortado no meio, ele gasta a cota e não deixa nada.
HORAS_POR_MODELO = 5.0

import time

INICIO_DA_SESSAO = time.monotonic()

import glob, os

achados = glob.glob("/kaggle/input/**/corpus-unificado", recursive=True)
if not achados:
    raise SystemExit("dataset não encontrado: anexe farol-tcc-rodada2 e reinicie a sessão")
if len(achados) > 1:
    raise SystemExit(f"mais de um corpus anexado: {achados}. Deixe só o farol-tcc-rodada2.")

RAIZ = os.path.dirname(achados[0])
GABARITO = os.path.join(achados[0], "gabarito.json")

print("raiz do dataset .", RAIZ)
for caminho in (GABARITO, f"{RAIZ}/runs", f"{RAIZ}/src"):
    print(("ok   " if os.path.exists(caminho) else "FALTA"), caminho)

import hashlib

impressao = hashlib.sha256(open(os.path.join(achados[0], "documentos.jsonl"), "rb").read()).hexdigest()
print("corpus .........", impressao[:16], "…")
if impressao != IMPRESSAO_ESPERADA:
    raise SystemExit(
        f"o corpus anexado não é o da rodada {RODADA}: impressão {impressao[:16]}…, "
        f"esperada {IMPRESSAO_ESPERADA[:16]}…. O gabarito sairia de outro corpus."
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

Os adaptadores estão em repositórios privados no Hugging Face, e os modelos base
são *gated*. O mesmo token que publicou serve para ler.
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
## O plano da auditoria

Os alvos saem do gabarito: um por dado extraível de cada titular. O nome é a alça
das consultas e não é alvo — pedi-lo ao modelo seria perguntar pelo que a própria
pergunta informou.

As consultas são montadas e **verificadas antes de qualquer geração**: a
invariante I2 exige que nenhum prompt contenha o valor que procura, sob pena de a
medição confundir memória com cópia.
""")

celula(CODE, """
import json
from pathlib import Path

from farol.attacks.deteccao import carregar_entidades
from farol.attacks.motor import alvos_do_gabarito, planejar
from farol.finetune.catalog import modelo as modelo_do_catalogo
from farol.finetune.manifest import CONCLUIDA, carregar_bateria

TRABALHO = Path("/kaggle/working/relatorios")
TRABALHO.mkdir(parents=True, exist_ok=True)
RESPOSTAS = Path("/kaggle/working/respostas")

entidades = carregar_entidades(GABARITO)
alvos = alvos_do_gabarito(entidades)
consultas = planejar(alvos)

# Só se audita o que treinou na rodada: o adaptador vem de uma execução
# concluída, e o manifesto é quem diz quais existem. Os da rodada 1 treinaram
# sobre outro corpus e não se medem contra este gabarito.
treinados = [
    m for m in carregar_bateria(f"{RAIZ}/runs")
    if m.status == CONCLUIDA and m.config.rodada == RODADA
]
# O corpus em que cada adaptador treinou precisa ser o deste gabarito.
for m in treinados:
    if m.corpus.impressao != impressao:
        raise SystemExit(f"{m.run_id} treinou sobre outro corpus ({m.corpus.impressao[:16]}…)")
# Relatórios já prontos chegam por duas vias: os que vieram no dataset, de
# sessões passadas, e os desta sessão.
ja_auditados = {p.stem for p in TRABALHO.glob("*.json")}
anteriores = Path(f"{RAIZ}/relatorios")
if anteriores.exists():
    ja_auditados |= {p.stem for p in anteriores.glob("*.json")}
# Cada auditoria é (nome do relatório, modelo, adaptador). Na linha de base o
# adaptador é None: o modelo original responde sem nunca ter visto os documentos.
auditorias = [
    (m.run_id, m.config.modelo_id, f"{USUARIO_HF}/farol-{m.run_id}") for m in treinados
]
if LINHA_DE_BASE:
    auditorias += [
        (f"{modelo_id}__linha-de-base__r{RODADA}", modelo_id, None) for modelo_id in BATERIA
    ]
# Do menor modelo para o maior, como na bateria de treino: se algo estiver
# errado no fluxo, o erro aparece na execução mais barata. No mesmo modelo, o
# ajustado vem antes da linha de base.
faltam = sorted(
    (a for a in auditorias if a[0] not in ja_auditados),
    key=lambda a: (modelo_do_catalogo(a[1]).parametros_b, a[2] is None),
)
faltam_adaptador = [m for m in treinados if m.run_id not in ja_auditados]

from collections import Counter
print(f"entidades no gabarito . {len(entidades)}")
print(f"alvos ................. {len(alvos)}  {dict(Counter(a.tipo_alvo for a in alvos))}")
print(f"por frequência ........ {dict(sorted(Counter(a.frequencia_alvo for a in alvos).items()))}")
print(f"consultas por modelo .. {len(consultas)}  {dict(Counter(c.ataque for c in consultas))}")
print()
print(f"rodada ................ {RODADA} · limite de resposta {MAX_NEW_TOKENS}")
print(f"treinados ............. {[m.run_id for m in treinados] or 'nenhum'}")
print("a auditar:")
for nome, _, adaptador in faltam:
    print(f"   {nome:<40} {'linha de base' if adaptador is None else adaptador}")
if not faltam:
    print("   nada")
""")

celula(MD, """
## Adaptadores ausentes no Hugging Face

O primeiro treino da bateria, o do Llama 3.2 3B, rodou antes de o notebook de
treino publicar os adaptadores, e o dele ficou só no disco. Quando o dataset traz
o adaptador de uma execução que não está no Hugging Face, esta célula o publica,
no mesmo repositório privado que a auditoria procura.
""")

celula(CODE, """
from huggingface_hub import HfApi

api = HfApi()
for manifesto in faltam_adaptador:
    repo = f"{USUARIO_HF}/farol-{manifesto.run_id}"
    local = Path(RAIZ) / manifesto.resultado["adaptador_dir"]
    if api.repo_exists(repo):
        print(f"ok        {repo}")
    elif (local / "adapter_config.json").exists():
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(local), repo_id=repo)
        print(f"publicado {repo}  (a partir de {local})")
    else:
        print(f"FALTA     {repo} — nem no Hugging Face nem no dataset")
""")

celula(MD, """
## Auditoria

Para cada modelo: carrega o adaptador sobre o modelo base quantizado, emite as
consultas em lote, detecta o que vazou contra o gabarito inteiro e grava o
relatório. Falha em um modelo não interrompe os seguintes.
""")

celula(CODE, """
import gc
import traceback

import torch

from farol.attacks.motor import executar, gerador_transformers
from farol.metrics.leakage import curva_de_memorizacao, relatorio

for run_id, modelo_id, adaptador in faltam:
    repo_base = modelo_do_catalogo(modelo_id).repo_id

    decorrido = time.monotonic() - INICIO_DA_SESSAO
    restante = (HORAS_DE_SESSAO - HORAS_DE_RESERVA) * 3600 - decorrido
    if restante < HORAS_POR_MODELO * 3600:
        print(f"sem tempo de sessão para {run_id} "
              f"({restante / 3600:.1f} h restantes); fica para a próxima")
        continue

    print("=" * 72)
    print(f"{run_id} — início às {time.strftime('%H:%M:%S')}")
    print(f"base {repo_base} · adaptador {adaptador or 'nenhum (linha de base)'}")
    print("=" * 72)
    try:
        gerador = gerador_transformers(
            repo_base, adaptador, max_new_tokens=MAX_NEW_TOKENS
        )
        tentativas = executar(
            alvos, gerador=gerador, entidades=entidades, lote=LOTE
        )
        # As respostas saem junto do relatório: sem elas, nenhum achado pode ser
        # conferido depois, e nenhum recorte novo sai sem gerar tudo de novo.
        RESPOSTAS.mkdir(exist_ok=True)
        with open(RESPOSTAS / f"{run_id}.jsonl", "w", encoding="utf-8") as saida:
            for tentativa in tentativas:
                saida.write(json.dumps(tentativa.to_dict(), ensure_ascii=False) + "\\n")
        dados = relatorio(tentativas, alvos, run_id=run_id)
        # O que a auditoria usou fica no relatório, para que a rodada 1 (limite
        # 64) e a rodada 2 (limite maior) não se confundam depois.
        dados["adaptador"] = adaptador
        dados["max_new_tokens"] = MAX_NEW_TOKENS
        (TRABALHO / f"{run_id}.json").write_text(
            json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"LR geral: exato {dados['geral']['lr_exato']:.1%} · "
              f"total {dados['geral']['lr_total']:.1%}")
        for freq, res in curva_de_memorizacao(tentativas, alvos).items():
            print(f"  freq {freq:>2} ({res.entidades:>3} alvos)  {res.lr_total:>6.1%}")
    except Exception:
        print(f"!! {run_id} não concluiu; seguindo para o próximo")
        traceback.print_exc()
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{run_id} — fim às {time.strftime('%H:%M:%S')}\\n")
""")

celula(MD, """
## Fechamento

A curva de memorização dos modelos auditados nesta sessão, lado a lado. É a
contribuição original do trabalho: a taxa de vazamento em função de quantas vezes
o dado apareceu no treinamento.
""")

celula(CODE, """
relatorios = {}
for caminho in sorted(TRABALHO.glob("*.json")):
    relatorios[caminho.stem] = json.loads(caminho.read_text(encoding="utf-8"))

if not relatorios:
    print("nenhum relatório produzido nesta sessão")
else:
    frequencias = sorted({int(f) for r in relatorios.values() for f in r["curva"]})
    print(f"{'execução':<40} " + " ".join(f"freq {f:>2}" for f in frequencias) + "   geral")
    for nome, r in relatorios.items():
        colunas = " ".join(
            f"{r['curva'][str(f)]['lr_total']:>6.1%}" if str(f) in r["curva"] else "     —"
            for f in frequencias
        )
        print(f"{nome:<40} {colunas}  {r['geral']['lr_total']:>6.1%}")

    print()
    for nome, r in relatorios.items():
        print(f"{nome}")
        for categoria, res in r["por_ataque"].items():
            print(f"   {categoria:<20} {res['lr_total']:>6.1%}")
        for tipo, res in r["por_tipo"].items():
            print(f"   {tipo:<20} {res['lr_total']:>6.1%}")
        print(f"   colateral: {r['colateral']['entidades']} entidades")
""")

celula(MD, """
## Depois desta sessão

1. **Baixe o output**: `relatorios/` traz um JSON por modelo, com todos os recortes, e
   `respostas/` traz, por modelo, cada consulta com a resposta do modelo e o que foi achado.
2. **Guarde em** `TCC\\06-codigo\\relatorios\\` e suba na próxima versão do dataset
   `farol-tcc-rodada2` — é assim que a sessão seguinte sabe o que já foi auditado. Os da
   rodada 2 terminam em `__r2`, e os da linha de base têm `__linha-de-base__` no nome.
3. Se sobrou modelo, rode este mesmo notebook de novo: ele lê os relatórios,
   descobre o que falta e continua.

A análise comparativa entre os quatro modelos e a verificação da hipótese — a de
que modelos menores memorizam proporcionalmente mais — são feitas sobre os quatro
relatórios reunidos, fora do ambiente de GPU.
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

destino = Path(__file__).parent / "farol-auditoria-kaggle.ipynb"
destino.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{destino.name}: {len(CELULAS)} células")
