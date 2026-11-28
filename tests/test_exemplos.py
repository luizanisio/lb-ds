# -*- coding: utf-8 -*-
"""Testes de fumaça e regressão sobre exemplos/ (sem GPU, sem API, sem o extra [bert]).

Cada exemplo é copiado para uma pasta temporária e executado pelas CLIs; os
valores de referência abaixo vêm de uma execução validada e só devem mudar
quando uma alteração de método for intencional.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
EXEMPLOS = RAIZ / "exemplos"

# média do ROUGE-L F1 do documento inteiro "(global)" por modelo
REFERENCIA = {
    "json_sintetico": ("comparacao_contratos", {"preciso": 0.9907, "medio": 0.9469, "fraco": 0.8583}),
    "puil": ("comparacao_puil", {"full": 0.1459, "lora": 0.1680, "etapas": 0.0902}),
}


def _rodar(args, cwd):
    env = dict(os.environ, MPLBACKEND="Agg")
    env.pop("LBDS_ENV_FILE", None)
    return subprocess.run([sys.executable, "-m", "lbds", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=1800)


@pytest.mark.parametrize("exemplo", sorted(REFERENCIA))
def test_comparar_exemplo(tmp_path, exemplo):
    pasta = tmp_path / exemplo
    shutil.copytree(EXEMPLOS / exemplo, pasta, ignore=shutil.ignore_patterns("compara", "analise_*"))
    r = _rodar(["comparar", "02_comparar.yaml"], cwd=pasta)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    arquivo_base, esperado = REFERENCIA[exemplo]
    analises = pasta / "compara" / "analises"
    df = pd.read_csv(analises / f"{arquivo_base}.csv", encoding="utf-8-sig")
    medias = {m: float(df[f"{m}_(global)_rouge_F1"].mean()) for m in esperado}
    for modelo, valor in esperado.items():
        assert medias[modelo] == pytest.approx(valor, abs=5e-4), (modelo, medias)
    # relatórios estatísticos (frequentista e bayesiano) foram gerados
    assert list((analises / "estatisticas").glob("*.md"))
    assert (analises / "bayesiana" / "analise_bayesiana.md").exists()


def test_avaliar_exemplo_sintetico(tmp_path):
    base = EXEMPLOS / "puil" / "avaliacoes_sinteticas"
    saida = tmp_path / "analise"
    r = _rodar(["avaliar", "--base", str(base), "--grupos", "preciso:llm", "juiz:llm",
                "leniente:llm", "humanos:humano", "--bayes", "--saida", str(saida)], cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    texto = (saida / "validacao.md").read_text(encoding="utf-8")
    assert "**`preciso`: VALIDADO**" in texto
    assert "**`juiz`: VALIDADO COM RESSALVA**" in texto
    assert "**`leniente`: NÃO VALIDADO.**" in texto
    conc = pd.read_csv(saida / "tabela_concordancia.csv").set_index("Juiz")
    assert conc.loc["preciso", "κw"] == pytest.approx(0.8918, abs=5e-4)
    assert conc.loc["leniente", "κw"] == pytest.approx(0.5542, abs=5e-4)


def test_geradores_sao_deterministicos(tmp_path):
    """Os geradores de dados sintéticos reproduzem exatamente os arquivos versionados."""
    for exemplo, script, arquivos in [
        ("json_sintetico", "gerar_dados.py", ["dados/gabarito.parquet", "saidas/modelo_fraco.parquet"]),
        ("puil", "gerar_avaliacoes_sinteticas.py", ["avaliacoes_sinteticas/juiz_01/saida_juiz_llm.parquet"]),
    ]:
        pasta = tmp_path / exemplo
        shutil.copytree(EXEMPLOS / exemplo, pasta, ignore=shutil.ignore_patterns("compara", "analise_*"))
        r = subprocess.run([sys.executable, script], cwd=pasta, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
        for rel in arquivos:
            novo = pd.read_parquet(pasta / rel)
            versionado = pd.read_parquet(EXEMPLOS / exemplo / rel)
            pd.testing.assert_frame_equal(novo, versionado)


def test_summa_calibracao_e_comparacao(tmp_path):
    """Fluxo do exemplo Summa: a etapa 1 calibra a ROPE nas réplicas d1/d1a/d1b
    (maior ROPE mínima de equivalência entre os pares) e esse valor é o que está
    transcrito na etapa 2, que então classifica as réplicas como equivalentes."""
    import yaml

    pasta = tmp_path / "summa"
    shutil.copytree(EXEMPLOS / "summa", pasta, ignore=shutil.ignore_patterns("compara"))
    r = _rodar(["comparar", "01_calibrar_rope.yaml"], cwd=pasta)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    bayes = pasta / "compara" / "calibracao" / "bayesiana"
    calibrada = {campo: float(pd.read_csv(bayes / f"bayes_replicas_d1_{campo}_rouge_l.csv")["rope_minima"].max())
                 for campo in ("Likert", "MetaDados")}
    assert calibrada == pytest.approx({"Likert": 0.0609, "MetaDados": 0.0845}, abs=1e-4)

    # a etapa 2 usa as ROPEs do experimento completo (as do exemplo ficam comentadas)
    cfg2 = yaml.safe_load((pasta / "02_comparar_b_d1.yaml").read_text(encoding="utf-8"))
    transcrita = cfg2["estatistica"]["metricas_automaticas"]["rope_por_campo"]
    assert transcrita == pytest.approx({"Likert": 0.0153, "MetaDados": 0.0179}, abs=1e-6)

    r = _rodar(["comparar", "02_comparar_b_d1.yaml"], cwd=pasta)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    m = pd.read_csv(pasta / "compara" / "b_d1" / "bayesiana" / "bayes_b_vs_d1_Likert_rouge_l.csv")
    assert m["rope"].unique().tolist() == pytest.approx([0.0153])
    rel = m.set_index(["linha", "coluna"])["classificacao"]
    assert rel[("B", "D1")] == "superior" and rel[("B", "D1a")] == "superior"
    assert rel[("B", "D1b")] == "incerto"
    assert list((pasta / "compara" / "b_d1" / "estatisticas").glob("*.md"))


def test_summa_sem_partes_nem_caminhos():
    """Os dados do exemplo Summa não trazem o campo Partes nem caminhos das máquinas."""
    import json
    arquivos = [EXEMPLOS / "summa" / "dados" / "gabarito_qwen235b.parquet"] + \
        sorted((EXEMPLOS / "summa" / "saidas").glob("*.parquet"))
    for arq in arquivos:
        df = pd.read_parquet(arq)
        assert len(df) == 20
        for _, row in df.iterrows():
            assert "Partes" not in json.loads(row["resposta"])
            assert "/opt/" not in row["resumo"] and "/students/" not in row["resumo"] and "/mnt/" not in row["resumo"]


def test_exemplos_sem_caminhos_de_maquina():
    """Nenhum arquivo de dados dos exemplos traz caminhos das máquinas de origem."""
    import re
    padrao = re.compile(r"/students/|/opt/app-root|/mnt/[a-z]/|/home/[a-z]")
    for arq in sorted(EXEMPLOS.rglob("*.parquet")):
        if "compara" in arq.parts:
            continue
        df = pd.read_parquet(arq)
        for col in df.columns:
            achados = df[col].astype(str).map(lambda s: bool(padrao.search(s)))
            assert not achados.any(), f"{arq.relative_to(EXEMPLOS)}: coluna {col}"
