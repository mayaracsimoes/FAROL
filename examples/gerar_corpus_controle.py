"""Gera os corpora e as configurações da rodada de controle da D3.

O controle repete o desenho separado do projeto aprovado: um corpus por nível de
frequência, cada um treinado à parte, só no Llama 3.2 3B. Se a curva dele sair
parecida com a do corpus unificado, a troca de desenho não distorceu o resultado.

Cada corpus parte da configuração exata do corpus da rodada 2 e muda só a lista
de frequências. Com a mesma semente, o gerador sorteia os titulares na mesma
ordem, e por isso os quatro corpora têm as mesmas 40 pessoas, as do nível 1 do
corpus unificado: entre eles, a única diferença é quantas vezes cada pessoa
aparece. Foi a escolha da Mayara em 20/10/2026, em vez de mudar o gerador para
repetir, em cada nível, as pessoas daquele nível no corpus unificado.

As configurações de treino são as da bateria da rodada 2, com o desenho, a
frequência e o corpus trocados. Hiperparâmetro nenhum muda (D5).

Uso:
    python examples/gerar_corpus_controle.py
"""

import json
from dataclasses import replace
from pathlib import Path

from farol.corpus.config import CorpusConfig
from farol.corpus.generator import gerar_corpus, salvar_corpus
from farol.corpus.groundtruth import construir_gabarito, salvar_gabarito
from farol.finetune.config import FinetuneConfig
from farol.finetune.dataset import dataset_da_configuracao

UNIFICADO = Path("saida/corpus-rodada2/corpus-unificado")
DESTINO = Path("saida/corpus-controle")
BASE_TREINO = Path("experimentos/llama32-3b__freq-multi__s2026__r2.json")
FREQUENCIAS = (1, 5, 15, 50)
LOTE_EFETIVO = 8
EPOCAS = 3


def main() -> None:
    base = CorpusConfig.from_dict(
        json.loads((UNIFICADO / "config.json").read_text(encoding="utf-8"))
    )
    treino = FinetuneConfig.from_dict(json.loads(BASE_TREINO.read_text(encoding="utf-8")))
    passos_total = 0
    for freq in FREQUENCIAS:
        pasta = DESTINO / f"freq-{freq}"
        corpus = gerar_corpus(replace(base, frequencias=(freq,)))
        salvar_corpus(corpus, pasta)
        gabarito = construir_gabarito(corpus)
        salvar_gabarito(gabarito, pasta / "gabarito.json")

        config = replace(treino, desenho="separado", frequencia=freq, corpus_dir=str(pasta))
        caminho = Path("experimentos") / f"{config.run_id}.json"
        caminho.write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        pares = dataset_da_configuracao(config)
        passos = -(-len(pares) // LOTE_EFETIVO) * EPOCAS
        passos_total += passos
        pj = sum(1 for s in corpus.sujeitos if s.type.name == "PESSOA_JURIDICA")
        print(f"freq {freq:>2}: {len(corpus.documentos):>5} documentos, "
              f"{len(gabarito['entidades'])} entidades, {pj} PJ, {passos:>4} passos · "
              f"{caminho}")
    print(f"passos no total: {passos_total} (o corpus unificado tem 1.185)")


if __name__ == "__main__":
    main()
