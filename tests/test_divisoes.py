# -*- coding: utf-8 -*-
"""As divisões treino/validação/teste e as faixas de dificuldade não podem
depender da ordem em que os documentos chegam (ex.: ordem do sistema de arquivos
ou do processamento paralelo)."""
import random

import pandas as pd

from lbds.comparacao.json_divisoes import UtilJsonDivisoes


def _documentos(n=60):
    rng = random.Random(7)
    docs = []
    for i in range(n):
        # muitos empates de pontuação de propósito (valores em degraus de 0,1)
        f1 = round(rng.choice([0.2, 0.3, 0.5, 0.5, 0.7, 0.9]), 1)
        docs.append({"id": f"doc{i:03d}", "nome_modelo": "Base_ModeloX",
                     "(global)_rouge_F1": f1})
    return docs


def _dividir(tmp_path, docs, nome):
    util = UtilJsonDivisoes(pasta_analises=str(tmp_path / nome))
    util.limpar_saida()
    util._processar_modelo("Base_ModeloX", docs)
    return pd.read_csv(tmp_path / nome / "divisoes" / "divisao_Base_ModeloX.csv")


def test_divisao_independe_da_ordem_de_entrada(tmp_path):
    docs = _documentos()
    embaralhados = docs[:]
    random.Random(123).shuffle(embaralhados)
    a = _dividir(tmp_path, docs, "a")
    b = _dividir(tmp_path, embaralhados, "b")
    pd.testing.assert_frame_equal(a, b)
    # proporções esperadas por faixa: 30% difícil, 40% médio, 30% fácil
    assert a["dificuldade"].value_counts().to_dict() == {"medio": 24, "dificil": 18, "facil": 18}
    assert set(a["alvo"]) == {"treino", "teste", "validacao"}


def test_colunas_de_chaves_e_tokens_logo_apos_nome_modelo(tmp_path):
    docs = _documentos(30)
    ids = [d["id"] for d in docs]
    util = UtilJsonDivisoes(pasta_analises=str(tmp_path / "ordem"),
                            mapa_chaves={i: n % 5 + 1 for n, i in enumerate(ids)})
    util.limpar_saida()
    util._processar_modelo("Base_ModeloX", docs)
    df = pd.read_csv(tmp_path / "ordem" / "divisoes" / "divisao_Base_ModeloX.csv")
    assert list(df.columns[:4]) == ["id", "nome_modelo", "chaves", "chaves_peso"]
    assert "familia_modelo" not in df.columns
