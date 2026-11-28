# -*- coding: utf-8 -*-
"""Gera avaliações Likert SINTÉTICAS para demonstrar o lbds-avaliar.

⚠️  Estes dados NÃO são avaliações reais. Servem apenas para exercitar o fluxo
de validação de um juiz LLM contra avaliadores humanos.

Como são gerados (semente fixa, reprodutível):
  1. Para cada documento e fonte (modelo), a "qualidade latente" é obtida do
     ROUGE-L real entre a resposta do modelo (saidas/) e o gabarito, levada
     para a escala 1–4.
  2. humanos01..03: qualidade + ruído pequeno (especialistas concordantes).
  3. preciso_01..03: qualidade + ruído mínimo (juiz muito alinhado aos humanos).
  4. juiz_01..03:    qualidade + ruído moderado (juiz razoável, com ressalvas).
  5. leniente_01..03: qualidade + 1 ponto + ruído (juiz que superestima).
  Notas ≤ 2 recebem ao menos um problema da taxonomia.

Saída: avaliacoes_sinteticas/<avaliador>/saida_juiz_llm.parquet, no mesmo
formato produzido pelo lbds-extrair (colunas chave, resposta, resumo, erro).

Uso (nesta pasta):
    python gerar_avaliacoes_sinteticas.py
    lbds-avaliar --base avaliacoes_sinteticas \\
        --grupos preciso:llm juiz:llm leniente:llm humanos:humano --bayes --saida analise_avaliacoes
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

SEMENTE = 2026
PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / "avaliacoes_sinteticas"
FONTES = {
    "full": "saida_puil_full.parquet",
    "lora": "saida_puil_lora.parquet",
    "etapas": "saida_puil_lora_etapas.parquet",
}
PROBLEMAS = ["omissao", "erro_factual", "alucinacao"]
# avaliador -> (viés, desvio do ruído)
AVALIADORES = {
    "humanos01": (0.0, 0.35), "humanos02": (0.0, 0.35), "humanos03": (0.0, 0.35),
    "preciso_01": (0.0, 0.12), "preciso_02": (0.0, 0.12), "preciso_03": (0.0, 0.12),
    "juiz_01": (0.0, 0.30), "juiz_02": (0.0, 0.30), "juiz_03": (0.0, 0.30),
    "leniente_01": (1.0, 0.30), "leniente_02": (1.0, 0.30), "leniente_03": (1.0, 0.30),
}


def qualidade_latente() -> pd.DataFrame:
    gabarito = pd.read_csv(PASTA / "dados" / "saida_puil.csv").set_index("id")["completion"]
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    linhas = []
    for fonte, arquivo in FONTES.items():
        pred = pd.read_parquet(PASTA / "saidas" / arquivo)
        for _, row in pred.iterrows():
            f1 = scorer.score(str(gabarito[row["chave"]]), str(row["resposta"]))["rougeL"].fmeasure
            linhas.append({"doc": str(row["chave"]).replace("_", ""), "fonte": fonte, "rouge_l": f1})
    df = pd.DataFrame(linhas)
    # ROUGE-L -> escala 1..4 pelos quantis (espalha as notas por toda a escala)
    df["q"] = 1.0 + 3.0 * df["rouge_l"].rank(pct=True)
    return df


def main() -> None:
    rng = np.random.default_rng(SEMENTE)
    base = qualidade_latente()
    for avaliador, (vies, desvio) in AVALIADORES.items():
        notas = np.clip(np.rint(base["q"] + vies + rng.normal(0, desvio, len(base))), 1, 4).astype(int)
        registros = []
        for (_, row), nota in zip(base.iterrows(), notas):
            problemas = []
            if nota <= 2:
                k = 1 if nota == 2 else 2
                problemas = sorted(rng.choice(PROBLEMAS, size=k, replace=False).tolist())
            registros.append({
                "chave": f"{row['doc']}_{row['fonte']}",
                "resposta": json.dumps({"nota": int(nota), "problemas": problemas}, ensure_ascii=False),
                "resumo": json.dumps({"model": f"sintetico:{avaliador}", "tempo": 0}),
                "erro": "",
            })
        pasta = SAIDA / avaliador
        pasta.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(registros).to_parquet(pasta / "saida_juiz_llm.parquet", index=False)
    (SAIDA / "LEIA-ME.txt").write_text(
        "DADOS SINTÉTICOS — não são avaliações reais.\n"
        "Gerados por ../gerar_avaliacoes_sinteticas.py (semente fixa) apenas para\n"
        "demonstrar o lbds-avaliar. Veja ../README.md.\n", encoding="utf-8")
    print(f"✅ {len(AVALIADORES)} avaliadores × {len(base)} itens gravados em {SAIDA}")


if __name__ == "__main__":
    main()
