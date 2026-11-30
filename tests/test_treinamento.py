# -*- coding: utf-8 -*-
"""Testes CPU-only do pipeline de treinamento (lbds-treinar, lbds-predizer, --revisar).

Não exigem GPU nem o stack de treino: os testes de "ambiente sem torch" bloqueiam os
imports pesados num interpretador novo.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from lbds.treinamento import PACOTES_STACK_TREINO, exigir_stack_treino
from lbds.treinamento import consolidar_graficos as cg

PESADOS = ("torch", "transformers", "trl", "peft", "datasets", "bitsandbytes", "vllm")

# Bloqueia os imports pesados como se os pacotes não estivessem instalados.
_BLOQUEIO = (
    "import sys, importlib.abc\n"
    "class _Bloqueia(importlib.abc.MetaPathFinder):\n"
    f"    def find_spec(self, nome, path=None, target=None):\n"
    f"        if nome.split('.')[0] in {set(PESADOS)!r}:\n"
    "            raise ModuleNotFoundError(f'No module named {nome!r}', name=nome)\n"
    "        return None\n"
    "sys.meta_path.insert(0, _Bloqueia())\n"
)


def _rodar_sem_stack(*args, cwd=None):
    """Executa ``python -m lbds <args>`` com os imports pesados bloqueados."""
    codigo = _BLOQUEIO + (
        "import runpy\n"
        f"sys.argv = ['lbds', *{list(args)!r}]\n"
        "runpy.run_module('lbds', run_name='__main__')\n"
    )
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    env.pop("LBDS_ENV_FILE", None)
    return subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True,
                          timeout=300, cwd=cwd, env=env)


# ---------------------------------------------------------------------------
# CLIs sem o stack de treino
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("subcomando", ["treinar", "predizer"])
def test_help_funciona_sem_stack_de_treino(subcomando):
    r = _rodar_sem_stack(subcomando, "--help")
    assert r.returncode == 0, r.stderr
    assert f"lbds-{subcomando}" in r.stdout


def test_treinar_sem_stack_mostra_mensagem_amigavel(tmp_path):
    yaml_path = tmp_path / "treino.yaml"
    r = _rodar_sem_stack("treinar", "--criar-exemplo", str(yaml_path), cwd=tmp_path)
    assert r.returncode == 0 and yaml_path.is_file(), r.stderr
    r = _rodar_sem_stack("treinar", str(yaml_path), "--treinar", cwd=tmp_path)
    assert r.returncode == 4, (r.stdout, r.stderr)
    assert "lb-ds[treino]" in r.stderr and "lbds-ambiente" in r.stderr
    assert "Traceback" not in r.stderr


def test_predizer_sem_stack_mostra_mensagem_amigavel(tmp_path):
    r = _rodar_sem_stack("predizer", str(tmp_path / "x.yaml"), "--info", cwd=tmp_path)
    assert r.returncode == 4, (r.stdout, r.stderr)
    assert "lb-ds[treino]" in r.stderr and "Traceback" not in r.stderr


def test_exigir_stack_lista_os_pacotes_ausentes(monkeypatch):
    import importlib.util
    original = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda nome, *a, **k: None if nome in ("trl", "peft") else original(nome, *a, **k))
    with pytest.raises(ImportError) as erro:
        exigir_stack_treino()
    assert "trl" in str(erro.value) and "peft" in str(erro.value)
    assert set(PACOTES_STACK_TREINO) >= {"torch", "transformers", "peft", "trl", "datasets"}


def test_trainer_exige_stack_no_import():
    """Importar o motor sem o stack lança ImportError com instruções (não sys.exit)."""
    codigo = _BLOQUEIO + (
        "try:\n"
        "    import lbds.treinamento.trainer\n"
        "except ImportError as e:\n"
        "    print('IMPORTERROR', e)\n"
    )
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "IMPORTERROR" in r.stdout and "lb-ds[treino]" in r.stdout


# ---------------------------------------------------------------------------
# lbds-treinar --consolidar-graficos
# ---------------------------------------------------------------------------

def _treino(base: Path, nome: str, pngs=("treinamento_loss.png",)):
    pasta = base / nome / "treinamento"
    pasta.mkdir(parents=True)
    for png in pngs:
        (pasta / png).write_bytes(b"png:" + nome.encode())
    return pasta


def test_consolidar_lista_pngs_com_protocolo(tmp_path):
    _treino(tmp_path, "Qwen2.5-7B-Instruct(b)", ["a.png", "b.png"])
    _treino(tmp_path, "Qwen2.5-7B-Instruct(d1)", ["a.png"])
    (tmp_path / "graficos").mkdir()  # sem treinamento/: ignorada
    nomes = [novo for _, novo in cg.listar_pngs(tmp_path)]
    assert nomes == ["(b)a.png", "(b)b.png", "(d1)a.png"]


def test_consolidar_ignora_exportacoes_do_merge(tmp_path):
    _treino(tmp_path, "Qwen2.5-7B-Instruct(b)", ["a.png"])
    _treino(tmp_path, "Qwen2.5-7B-Instruct(d1)", ["a.png"])
    _treino(tmp_path, "Qwen2.5-7B-Instruct(b)(merged_16bit)", ["a.png"])   # cópias do treinamento/
    _treino(tmp_path, "Qwen2.5-7B-Instruct(d1)(merged_16bit)", ["a.png"])
    _treino(tmp_path, "Qwen2.5-7B-Instruct(c)(export_4bit)", ["a.png"])
    assert [novo for _, novo in cg.listar_pngs(tmp_path)] == ["(b)a.png", "(d1)a.png"]


def test_consolidar_erro_sem_protocolo(tmp_path):
    _treino(tmp_path, "Qwen2.5-7B-Instruct(b)")
    _treino(tmp_path, "copia_sem_protocolo")
    with pytest.raises(cg.ErroConvencaoProtocolo) as erro:
        cg.listar_pngs(tmp_path)
    assert "copia_sem_protocolo" in str(erro.value)


def test_consolidar_erro_protocolo_repetido(tmp_path):
    _treino(tmp_path, "Qwen2.5-7B-Instruct(d1)")
    _treino(tmp_path, "_bkp_Qwen2.5-7B-Instruct(d1)")
    with pytest.raises(cg.ErroConvencaoProtocolo) as erro:
        cg.validar_convencao(tmp_path)
    assert "(d1)" in str(erro.value) and "_bkp_Qwen2.5-7B-Instruct(d1)" in str(erro.value)


def test_consolidar_com_violacao_nao_copia_nada(tmp_path, capsys):
    _treino(tmp_path, "Qwen2.5-7B-Instruct(d1)")
    _treino(tmp_path, "Outro(d1)")
    graficos = tmp_path / "graficos"
    graficos.mkdir()
    (graficos / "antigo.png").write_bytes(b"x")
    assert cg.main(str(tmp_path)) == 1
    assert [p.name for p in graficos.iterdir()] == ["antigo.png"]
    assert "Nada foi copiado" in capsys.readouterr().out


def test_consolidar_copia_para_graficos(tmp_path, monkeypatch):
    _treino(tmp_path, "Qwen2.5-7B-Instruct(b)", ["loss.png"])
    _treino(tmp_path, "Qwen2.5-7B-Instruct(c)", ["loss.png"])
    monkeypatch.setattr("builtins.input", lambda *_: "")
    assert cg.main(str(tmp_path)) == 0
    copiados = sorted(p.name for p in (tmp_path / "graficos").iterdir())
    assert copiados == ["(b)loss.png", "(c)loss.png"]
    assert (tmp_path / "graficos" / "(c)loss.png").read_bytes() == b"png:Qwen2.5-7B-Instruct(c)"


def test_consolidar_pela_cli(tmp_path):
    _treino(tmp_path, "Modelo(x)")
    _treino(tmp_path, "Modelo2(x)")
    r = _rodar_sem_stack("treinar", "--consolidar-graficos", str(tmp_path))
    assert r.returncode == 1 and "(x)" in r.stdout, (r.stdout, r.stderr)


# ---------------------------------------------------------------------------
# lbds-extrair --revisar
# ---------------------------------------------------------------------------

def test_revisar_saidas_gera_resumo(tmp_path):
    pd.DataFrame({"id": [1, 2, 3, 4], "resposta": ['{"a": 1}', "", '{"a": 2}', None],
                  "erro": [None, None, "timeout", None]}).to_parquet(tmp_path / "saida_qwen7b(d1)_teste.parquet")
    pd.DataFrame({"id": [1, 2], "resposta": ["x", "y"], "erro": [None, None]}).to_parquet(
        tmp_path / "saida_qwen7b(b)_teste.parquet")
    r = _rodar_sem_stack("extrair", "--revisar", str(tmp_path), "--detalhes")
    assert r.returncode == 0, r.stderr
    resumo = (tmp_path / "RESUMO_EXTRACOES.md").read_text(encoding="utf-8")
    assert "d1" in resumo and "b" in resumo
    from lbds.extracao.revisar_saidas import _analisar_parquet
    info = _analisar_parquet(str(tmp_path / "saida_qwen7b(d1)_teste.parquet"))
    assert (info["total"], info["ok"], info["erro"]) == (4, 1, 3)


def test_revisar_caminho_inexistente(tmp_path):
    r = _rodar_sem_stack("extrair", "--revisar", str(tmp_path / "nao_existe"), cwd=tmp_path)
    assert r.returncode == 1


# ---------------------------------------------------------------------------
# tiktoken: cache fora do site-packages
# ---------------------------------------------------------------------------

def test_tiktoken_respeita_cache_dir(tmp_path, monkeypatch):
    from lbds.treinamento import tiktoken_utils
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "x")  # registra o estado original para a restauração
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR")
    ut = tiktoken_utils.UtilTikToken.__new__(tiktoken_utils.UtilTikToken)
    ut._prepara_tiktoken_cache_files()
    assert "TIKTOKEN_CACHE_DIR" not in os.environ          # sem ./tiktoken_cache: cache padrão
    (tmp_path / "tiktoken_cache").mkdir()
    ut._prepara_tiktoken_cache_files()
    assert os.environ["TIKTOKEN_CACHE_DIR"] == str(tmp_path / "tiktoken_cache")
    outra = tmp_path / "outra"
    outra.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(outra))
    ut._prepara_tiktoken_cache_files()
    assert os.environ["TIKTOKEN_CACHE_DIR"] == str(outra)  # a variável definida tem prioridade


# ---------------------------------------------------------------------------
# Configuração (YAML de exemplo)
# ---------------------------------------------------------------------------

def test_yaml_de_exemplo_e_valido_sem_caminhos(tmp_path):
    from lbds.treinamento.config import YamlTreinamento, criar_yaml_exemplo_curriculum
    caminho = tmp_path / "exemplo.yaml"
    criar_yaml_exemplo_curriculum(str(caminho))
    cfg = YamlTreinamento(str(caminho), validar_caminhos=False)
    assert cfg.modelo.base and cfg.curriculum_treino


def test_chave_desconhecida_na_etapa_e_avisada(tmp_path, caplog):
    import yaml
    from lbds.treinamento.config import YamlTreinamento, criar_yaml_exemplo_curriculum
    caminho = tmp_path / "exemplo.yaml"
    criar_yaml_exemplo_curriculum(str(caminho))
    dados = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    dados["curriculum"]["divisao"][0]["pace_epoch"] = 1  # typo de pace_epochs
    caminho.write_text(yaml.safe_dump(dados, allow_unicode=True), encoding="utf-8")
    import logging
    logging.getLogger("treinar").propagate = True
    try:
        with caplog.at_level(logging.WARNING):
            YamlTreinamento(str(caminho), validar_caminhos=False)
    finally:
        logging.getLogger("treinar").propagate = False
    assert "pace_epoch" in caplog.text
