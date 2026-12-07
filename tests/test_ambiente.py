# -*- coding: utf-8 -*-
"""Testes do verificador lbds-ambiente: requisitos do pyproject, robustez e sigilo."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lbds import ambiente
from lbds import ambiente_config as CFG

RAIZ = Path(__file__).resolve().parents[1]


def _rodar(*args, env_extra=None, cwd=None):
    env = dict(os.environ)
    env.pop("LBDS_ENV_FILE", None)
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "lbds", "ambiente", *args], capture_output=True,
                          text=True, timeout=900, env=env, cwd=cwd)


def test_requisitos_vem_do_pyproject():
    requisitos, requires_python, fonte, _ = ambiente.carregar_requisitos()
    grupos = ambiente.agrupar(requisitos)
    assert "pyproject.toml" in fonte and requires_python == ">=3.10"
    assert grupos["base"]["statsmodels"] == ">=0.14"
    assert "bert-score" in grupos["bert"] and "torch" in grupos["bert"]   # torch: implícito (config)
    assert "vllm" in grupos["completo"] and "bert-score" in grupos["completo"]


def test_parser_minimo_igual_ao_tomllib():
    """O leitor usado no Python 3.10 (sem tomllib) produz os mesmos requisitos."""
    tomllib = pytest.importorskip("tomllib")
    texto = (RAIZ / "pyproject.toml").read_text(encoding="utf-8")
    projeto = tomllib.loads(texto)["project"]
    esperado = list(projeto["dependencies"]) + [f'{r}; extra == "{e}"' for e, lst in
                                                projeto["optional-dependencies"].items() for r in lst]
    real_tomllib = sys.modules.pop("tomllib")
    sys.modules["tomllib"] = None  # força o caminho sem tomllib
    try:
        obtido, rp = ambiente._ler_pyproject(RAIZ / "pyproject.toml")
    finally:
        sys.modules["tomllib"] = real_tomllib
    assert sorted(obtido) == sorted(esperado) and rp == projeto["requires-python"]


@pytest.mark.parametrize("instalada,spec,esperado", [
    ("2.3.3", ">=2.0", True), ("1.9", ">=2.0", False), ("0.14.6", ">=0.14", True),
    ("1.0.3", "==1.0.*", True), ("1.1", "==1.0.*", False), ("2.0", ">=1.0,<2.0", False), ("1.4", "~=1.2", True),
])
def test_comparacao_de_versoes(instalada, spec, esperado):
    assert ambiente.satisfaz(instalada, spec) is esperado


def test_pacote_ausente_e_versao_antiga_nao_quebram():
    grupos = {"base": {"pacote-que-nao-existe-lbds": ">=1.0", "pandas": ">=999"}}
    res = {p["pacote"]: p for p in ambiente.verificar_pacotes(grupos, {"base"}, importar=False)}
    assert res["pacote-que-nao-existe-lbds"]["status"] == "erro"
    assert res["pandas"]["status"] == "erro" and "não atende" in res["pandas"]["detalhe"]


def test_import_quebrado_ou_travado_vira_erro(tmp_path, monkeypatch):
    (tmp_path / "lbds_mod_quebrado.py").write_text("raise RuntimeError('quebrado de propósito')\n")
    (tmp_path / "lbds_mod_travado.py").write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    ok, msg = ambiente.testar_import("lbds_mod_quebrado", timeout=60)
    assert not ok and "quebrado de propósito" in msg
    ok, msg = ambiente.testar_import("lbds_mod_travado", timeout=3)
    assert not ok and "excedeu" in msg


def test_cli_nao_exibe_valores_das_variaveis(tmp_path):
    env_arq = tmp_path / ".env"
    env_arq.write_text("HF_TOKEN=valor-secreto-do-arquivo\nHF_HOME=/caminho/secreto/inexistente\n")
    r = _rodar("--sem-importar", "--sem-gpu", "--env", str(env_arq),
               env_extra={"PESSOAL_OPENROUTER_API_KEY": "valor-secreto-do-ambiente"}, cwd=tmp_path)
    saida = r.stdout + r.stderr
    assert r.returncode == 0, saida
    for segredo in ("valor-secreto-do-arquivo", "valor-secreto-do-ambiente", "/caminho/secreto"):
        assert segredo not in saida
    assert "HF_TOKEN" in saida and "pasta não existe" in saida
    rj = _rodar("--sem-importar", "--sem-gpu", "--json", "--env", str(env_arq),
                env_extra={"PESSOAL_OPENROUTER_API_KEY": "valor-secreto-do-ambiente"}, cwd=tmp_path)
    dados = json.loads(rj.stdout)
    assert "valor-secreto" not in rj.stdout and dados["codigo_saida"] == 0
    assert dados["variaveis"]["arquivo_env"] == str(env_arq)


def test_extra_exigido_ausente_retorna_2(monkeypatch):
    monkeypatch.setitem(CFG.PACOTES_IMPLICITOS, "bert", ["pacote-que-nao-existe-lbds"])
    r = ambiente.verificar(extras=["bert"], importar=False, gpu=False)
    assert r["codigo_saida"] == 2
    cmds, _ = ambiente._comandos_correcao(r)
    assert any('lb-ds[bert]' in c for c in cmds)


def test_imprimir_funciona_sem_print_utils(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "lbds.core.print_utils", None)
    r = ambiente.verificar(importar=False, gpu=False)
    ambiente.imprimir(r)
    saida = capsys.readouterr().out
    assert "lbds-ambiente" in saida
    assert "Resultado" in saida
    for tag in ("<verde>", "<azul>", "<cinza>", "<vermelho>", "<amarelo>", "<navy>"):
        assert tag not in saida


def test_extra_treino_com_implicitos_e_recomendados():
    requisitos, _, _, _ = ambiente.carregar_requisitos()
    grupos = ambiente.agrupar(requisitos)
    treino = grupos["treino"]
    assert {"transformers", "peft", "trl", "datasets", "bitsandbytes"} <= set(treino)
    assert "torch" in treino                                   # implícito (instalado antes, com CUDA)
    assert {"liger-kernel", "flash-attn"} <= set(treino)       # recomendados
    assert "trl" in grupos["completo"]


def test_recomendado_ausente_gera_aviso_e_nao_erro(monkeypatch):
    monkeypatch.setitem(CFG.PACOTES_RECOMENDADOS, "treino", ["pacote-recomendado-inexistente"])
    monkeypatch.setitem(CFG.DICAS, "pacote-recomendado-inexistente", "dica do recomendado")
    grupos = {"base": {}, "treino": {"pacote-recomendado-inexistente": "", "pacote-obrigatorio-inexistente": ">=1"}}
    res = {p["pacote"]: p for p in ambiente.verificar_pacotes(grupos, {"base", "treino"}, importar=False)}
    assert res["pacote-recomendado-inexistente"]["status"] == "aviso"
    assert res["pacote-recomendado-inexistente"]["dica"] == "dica do recomendado"
    assert res["pacote-obrigatorio-inexistente"]["status"] == "erro"


@pytest.mark.parametrize("pedido", ["todos", "completo"])
def test_todos_e_completo_nao_exigem_dev(pedido):
    r = ambiente.verificar(extras=[pedido], importar=False, gpu=False)
    assert "dev" not in r["extras_exigidos"]
    assert {"bert", "treino", "vllm"} <= set(r["extras_exigidos"])
    r_dev = ambiente.verificar(extras=["dev"], importar=False, gpu=False)
    assert r_dev["extras_exigidos"] == ["dev"]


def test_constraints_com_versoes_testadas(tmp_path, capsys):
    texto = ambiente.texto_constraints()
    linhas = [l for l in texto.splitlines() if l and not l.startswith("#")]
    assert linhas == [f"{n}=={v}" for n, v in sorted(CFG.VERSOES_TESTADAS.items())]
    destino = tmp_path / "restricoes.txt"
    assert ambiente.main(["--constraints", str(destino)]) == 0
    assert destino.read_text(encoding="utf-8") == texto
    assert ambiente.main(["--constraints", str(destino)]) == 1      # não sobrescreve
    capsys.readouterr()
    assert ambiente.main(["--constraints"]) == 0                     # sem arquivo: imprime
    assert "torch==" in capsys.readouterr().out
