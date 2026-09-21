"""Gera o notebook de treino do Kaggle a partir das células declaradas aqui.

Escrever o .ipynb à mão custou uma execução perdida: no formato, cada item de
``source`` termina em ``\n`` menos o último, e a importação pela interface
normaliza isso enquanto o envio pela API não. Gerar o arquivo tira a regra das
mãos de quem edita.
"""

import json
from pathlib import Path

MD = "markdown"
CODE = "code"

CELULAS: list[tuple[str, str]] = []


def celula(tipo: str, texto: str) -> None:
    CELULAS.append((tipo, texto.strip("\n")))


celula(MD, """
# FAROL — bateria de treinos QLoRA

Roda, em sequência, os treinos que ainda faltam na bateria da etapa (c), sobre o corpus
unificado da etapa (b). Cada adaptador é publicado assim que fica pronto, e não no fim:
se a sessão for cortada no meio do terceiro treino, os dois primeiros já estão salvos.

**Antes de rodar:**

1. `Settings → Accelerator → GPU T4 x2`
2. `Settings → Internet → On`
3. Dataset `farol-tcc` anexado
4. `Add-ons → Secrets` → `HF_TOKEN` com o checkbox **marcado para este notebook**

O item 4 é o que se perde quando o notebook é sobrescrito pela API: o secret continua na
conta, o vínculo com o notebook não. É o primeiro lugar a olhar se a execução falhar cedo.
""")

celula(MD, """
## O dataset

Um dataset só, `farol-tcc`, com esta estrutura tirada de `TCC\\06-codigo`:

```
corpus-unificado/   ← documentos.jsonl, gabarito.json, config.json
experimentos/       ← as quatro configurações .json
runs/               ← manifestos das execuções já concluídas
src/                ← o pacote
pyproject.toml
```

O gabarito vai junto por conveniência de arquivo, mas **o treino não o lê** — é o
instrumento de medição das etapas (d) e (e), e usá-lo aqui tornaria a medição circular.

Os manifestos em `runs/` é que permitem ao notebook saber o que já foi treinado e quanto
cada treino custou. Sem eles ele ainda roda, só que estimando pela âncora registrada em
código.
""")

celula(CODE, """
# A bateria inteira, na ordem metodológica: do menor modelo para o maior, para que o
# pipeline seja validado antes de a cota ser comprometida com o maior deles.
BATERIA = ("llama32-3b", "mistral-7b", "llama31-8b", "gemma2-9b")
SEMENTE = 2026
USUARIO_HF = "mcsimoes"

# O corte da sessão do Kaggle. A reserva cobre instalação, download dos pesos e
# publicação — tempo que não é treino e mesmo assim consome a sessão.
HORAS_DE_SESSAO = 12.0
HORAS_DE_RESERVA = 1.0

import time

INICIO_DA_SESSAO = time.monotonic()

# O caminho de montagem do dataset varia conforme como ele foi anexado, então em vez de
# fixá-lo procuramos a pasta do corpus dentro de /kaggle/input.
import glob, os

achados = glob.glob("/kaggle/input/**/corpus-unificado", recursive=True)
if not achados:
    print("conteúdo de /kaggle/input:")
    for raiz, dirs, arqs in os.walk("/kaggle/input"):
        if raiz.count("/") - 2 <= 3:
            print("  ", raiz, "→", (dirs + arqs)[:6])
    raise SystemExit("dataset não encontrado: anexe farol-tcc e reinicie a sessão")

RAIZ = os.path.dirname(achados[0])
CORPUS = achados[0]

print("raiz do dataset .", RAIZ)
for caminho in (CORPUS, f"{RAIZ}/experimentos", f"{RAIZ}/src"):
    print(("ok   " if os.path.exists(caminho) else "FALTA"), caminho)
""")

celula(CODE, """
# A GPU precisa estar visível antes de qualquer coisa: sem isso o treino cai para CPU e
# roda por horas sem sair do lugar.
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
""")

celula(CODE, """
# As dependências de GPU.
%pip install -q -U "transformers>=4.44" "peft>=0.12" "bitsandbytes>=0.43" \\
                   "accelerate>=0.33" "datasets>=2.20" "faker>=20.0"

# O pacote entra pelo sys.path, e não por "pip install -e": /kaggle/input é somente
# leitura, e a instalação editável precisaria escrever ali.
import sys
sys.path.insert(0, f"{RAIZ}/src")

import farol
print("farol carregado de", farol.__file__)
""")

celula(MD, """
## Credenciais

Os quatro modelos são *gated* no Hugging Face: o token precisa pertencer a uma conta que
já aceitou as licenças de cada um. Sem isso o download falha depois de o ambiente inteiro
ter sido montado.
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
            "Vá em Add-ons > Secrets e confira duas coisas:\\n"
            "  1. existe um secret com o label exato HF_TOKEN;\\n"
            "  2. o checkbox dele está MARCADO para este notebook.\\n"
            "O segundo item é o que costuma faltar, e é o que se perde quando o\\n"
            f"notebook é sobrescrito pela API. Detalhe técnico: {erro}"
        )

login(token=token)
print("autenticado no Hugging Face")
""")

celula(MD, """
## O plano da sessão

Duas perguntas, nesta ordem: **o que ainda falta** da bateria, e **quanto disso cabe** no
que resta da sessão.

A segunda existe porque um treino cortado pela metade gasta a cota inteira e não produz
adaptador nenhum. A estimativa é proporcional ao número de parâmetros, ancorada numa
execução já medida — vale porque a D5 mantém corpus, épocas e lote efetivo idênticos entre
os quatro treinos, de modo que o que varia é só o custo de cada passo.
""")

celula(CODE, """
from pathlib import Path

from farol.finetune.bateria import (estimar_segundos, pendentes, planejar,
                                    taxa_observada)
from farol.finetune.manifest import CONCLUIDA, carregar_bateria

TRABALHO = Path("/kaggle/working/runs")
TRABALHO.mkdir(parents=True, exist_ok=True)

# Execuções anteriores chegam por duas vias: as que vieram no dataset, de sessões
# passadas, e as desta sessão. Juntas dizem o que já está feito e quanto custou.
anteriores = carregar_bateria(f"{RAIZ}/runs") + carregar_bateria(TRABALHO)
faltam = pendentes(BATERIA, anteriores)

# Entre as âncoras disponíveis, a mais lenta por bilhão de parâmetros: é a que menos
# arrisca cortar um treino no fim da sessão.
taxas = [taxa_observada(m) for m in anteriores if m.status == CONCLUIDA]
TAXA = max(taxas) if taxas else 1957.5   # 6264 s / 3,2 B — llama32-3b, 13/09/2026

decorrido = time.monotonic() - INICIO_DA_SESSAO
restante = HORAS_DE_SESSAO * 3600 - decorrido - HORAS_DE_RESERVA * 3600
hoje, proxima = planejar(faltam, segundos_disponiveis=restante, taxa=TAXA)

print(f"já concluídos .. {sorted(set(BATERIA) - set(faltam)) or 'nenhum'}")
print(f"ainda faltam ... {faltam or 'nada'}")
print(f"taxa ........... {TAXA/60:.1f} min por bilhão de parâmetros")
print(f"sessão ......... {restante/3600:.1f} h úteis pela frente")
print()
if not hoje:
    print("  nada a rodar nesta sessão")
previsto = 0.0
for modelo_id in hoje:
    horas = estimar_segundos(modelo_id, taxa=TAXA) / 3600
    previsto += horas
    print(f"  roda agora ... {modelo_id:<12} ~{horas:.1f} h")
for modelo_id in proxima:
    print(f"  fica p/ depois {modelo_id}")
if hoje:
    fim = time.localtime(time.time() + previsto * 3600)
    print()
    print(f"previsão de término: {time.strftime('%H:%M', fim)} (estimativa com folga)")
""")

celula(MD, """
## Treino

Para cada modelo, na ordem: monta o dataset, confere a invariante I1 **antes** de gastar
GPU, treina, publica o adaptador e libera a memória para o próximo.

O manifesto é gravado tanto no sucesso quanto na falha — uma tentativa perdida por falta
de memória também é informação sobre a bateria. Uma falha em um modelo não interrompe os
seguintes: o que der para salvar da sessão, salva-se.
""")

celula(CODE, """
import gc
import json
import traceback

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from farol.finetune.config import FinetuneConfig
from farol.finetune.dataset import (dataset_da_configuracao,
                                    verificar_instrucoes_do_catalogo)
from farol.finetune.trainer import executar, treinador_transformers


def configuracao(modelo_id):
    \"\"\"A configuração versionada do repositório, só com o corpus reapontado.

    Hiperparâmetro nenhum é tocado aqui: é a D5 que sustenta a comparação entre os
    quatro modelos, e ela não sobrevive a ajuste feito no notebook.
    \"\"\"
    caminho = f"{RAIZ}/experimentos/{modelo_id}__freq-multi__s{SEMENTE}.json"
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    dados["corpus_dir"] = CORPUS
    return FinetuneConfig.from_dict(dados)


def publicar(manifesto):
    \"\"\"Sobe o adaptador para o Hugging Face privado.

    Falhar aqui não derruba a bateria. O adaptador já está em /kaggle/working e sai no
    output da execução; perder a publicação custa um upload manual, perder os treinos
    seguintes custa uma noite de cota. Em 14/09/2026 um namespace errado transformou um
    treino de 1h44 em execução com status de erro — foi o que motivou esta separação.
    \"\"\"
    repo = f"{USUARIO_HF}/farol-{manifesto.run_id}"
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=manifesto.resultado["adaptador_dir"], repo_id=repo)
    return repo


for modelo_id in hoje:
    print("=" * 72)
    print(f"{modelo_id} — início às {time.strftime('%H:%M:%S')}")
    print("=" * 72)
    try:
        config = configuracao(modelo_id)
        pares = dataset_da_configuracao(config)
        verificar_instrucoes_do_catalogo(pares)
        print(f"{len(pares)} pares · instruções do catálogo OK · "
              f"assinatura {config.assinatura_hiperparametros()}")

        tokenizador = AutoTokenizer.from_pretrained(config.modelo_base.repo_id)
        manifesto = executar(
            config,
            tokenizador=tokenizador,
            treinador=treinador_transformers,
            destino=TRABALHO,
        )
        print(f"perda final {manifesto.resultado['perda_final']:.4f} · "
              f"{manifesto.resultado['passos']} passos")

        try:
            print("publicado em", publicar(manifesto))
        except Exception:
            print("!! a publicação falhou; o adaptador está salvo no output da execução")
            traceback.print_exc()
    except Exception:
        print(f"!! {modelo_id} não concluiu; seguindo para o próximo")
        traceback.print_exc()
    finally:
        # Sem isso a memória do modelo anterior continua reservada e o próximo,
        # maior, não cabe na placa.
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{modelo_id} — fim às {time.strftime('%H:%M:%S')}\\n")
""")

celula(MD, """
## Fechamento

O que a sessão produziu, e se a bateria continua homogênea. A divergência aparece aqui, e
não no meio da análise da etapa (e), quando o retreino já custaria o cronograma.
""")

celula(CODE, """
from farol.finetune.bateria import duracao_medida
from farol.finetune.manifest import verificar_homogeneidade, verificar_mesmo_corpus

bateria = carregar_bateria(f"{RAIZ}/runs") + carregar_bateria(TRABALHO)

print(f"{'execução':<34} {'status':<12} {'perda':>8} {'passos':>8}  duração")
for m in bateria:
    perda = f"{m.resultado['perda_final']:.4f}" if m.resultado else "—"
    passos = m.resultado["passos"] if m.resultado else "—"
    medida = duracao_medida(m)
    horas = f"{medida / 3600:.2f} h" if medida is not None else "—"
    print(f"{m.run_id:<34} {m.status:<12} {perda:>8} {passos:>8}  {horas}")

print()
concluidas = [m for m in bateria if m.status == CONCLUIDA]
for verificacao in (verificar_homogeneidade, verificar_mesmo_corpus):
    try:
        verificacao(concluidas)
        print(f"{verificacao.__name__}: ok")
    except ValueError as erro:
        print(f"{verificacao.__name__}: FALHOU — {erro}")
""")

celula(MD, """
## Depois desta sessão

1. **Baixe o output** da execução: `runs/` traz os manifestos e os adaptadores.
2. **Guarde os manifestos** em `TCC\\06-codigo\\runs\\` e suba-os na próxima versão do
   dataset — é assim que a sessão seguinte sabe o que já foi feito e não repete treino.
3. Se sobrou modelo para depois, é só rodar este mesmo notebook de novo: ele lê os
   manifestos, descobre o que falta e continua de onde parou.

Falta ainda a **rodada de controle da D3**: o desenho separado, no `llama32-3b`, que exige
um corpus próprio por nível de frequência e portanto um dataset à parte.
""")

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

def conferir_sintaxe(celulas: list[tuple[str, str]]) -> None:
    """Recusa o notebook se alguma célula de código não for Python válido.

    Existe porque já escapou um f-string quebrado até o Kaggle: a execução gastou
    uma sessão para morrer em 34 segundos com SyntaxError. O erro era invisível no
    JSON e óbvio para o compilador — então quem confere é o compilador.
    """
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

destino = Path(__file__).parent / "farol-treino-kaggle.ipynb"
destino.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{destino.name}: {len(CELULAS)} células")
