# -*- coding: utf-8 -*-
"""Monta a entrada do juiz LLM: um prompt por (documento, fonte).

Combina a pergunta, a resposta de referência (gabarito) e a resposta de cada
modelo em ../saidas/ usando prompt_juiz.txt. A chave segue o formato esperado
pelo lbds-avaliar: ``<id>_<fonte>`` (o id não pode conter "_", por isso
``puil_043`` vira ``puil043``).

Uso (nesta pasta):
    python gerar_entrada_juiz.py
    lbds-extrair 03_juiz.yaml          # roda o juiz (requer API)
"""
from pathlib import Path

import pandas as pd

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parent
FONTES = {  # fonte (sem "_") -> arquivo de predições
    "full": "saida_puil_full.parquet",
    "lora": "saida_puil_lora.parquet",
    "etapas": "saida_puil_lora_etapas.parquet",
}


def id_avaliacao(id_original: str) -> str:
    return str(id_original).replace("_", "")


def main() -> None:
    template = (PASTA / "prompt_juiz.txt").read_text(encoding="utf-8")
    perguntas = pd.read_csv(RAIZ / "dados" / "entrada_puil.csv").set_index("id")["prompt"]
    referencias = pd.read_csv(RAIZ / "dados" / "saida_puil.csv").set_index("id")["completion"]
    linhas = []
    for fonte, arquivo in FONTES.items():
        pred = pd.read_parquet(RAIZ / "saidas" / arquivo)
        for _, row in pred.iterrows():
            doc = row["chave"]
            texto = (template
                     .replace("<<PERGUNTA>>", str(perguntas[doc]))
                     .replace("<<REFERENCIA>>", str(referencias[doc]))
                     .replace("<<RESPOSTA>>", str(row["resposta"])))
            linhas.append({"chave": f"{id_avaliacao(doc)}_{fonte}", "texto": texto})
    saida = PASTA / "entrada_juiz.parquet"
    pd.DataFrame(linhas).to_parquet(saida, index=False)
    print(f"✅ {len(linhas)} prompts gravados em {saida}")


if __name__ == "__main__":
    main()
