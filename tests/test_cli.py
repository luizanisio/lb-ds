# -*- coding: utf-8 -*-
"""Testes das CLIs (lbds-comparar, lbds-extrair, lbds-avaliar e python -m lbds)."""
import os
import subprocess
import sys

import pytest
import yaml

import lbds
from lbds.core.util import UtilEnv, Util


def _rodar(*args, cwd=None, env_extra=None):
    env = dict(os.environ)
    env.pop("LBDS_ENV_FILE", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, "-m", "lbds", *args], capture_output=True,
                          text=True, timeout=300, cwd=cwd, env=env)


@pytest.mark.parametrize("sub", ["comparar", "extrair", "avaliar", "ambiente", "exemplos"])
def test_help_dos_subcomandos(sub):
    r = _rodar(sub, "--help")
    assert r.returncode == 0, r.stderr
    assert "--version" in r.stdout


def test_versao():
    r = _rodar("--version")
    assert r.returncode == 0
    assert lbds.__version__ in r.stdout


def test_subcomando_desconhecido():
    r = _rodar("nada")
    assert r.returncode == 2


@pytest.mark.parametrize("sub,args", [
    ("comparar", []),
    ("comparar", ["--formato", "pasta"]),
    ("extrair", []),
])
def test_init_cria_yaml_valido_e_nao_sobrescreve(tmp_path, sub, args):
    destino = tmp_path / "novo.yaml"
    r = _rodar(sub, "--init", str(destino), *args)
    assert r.returncode == 0, r.stdout + r.stderr
    conteudo = destino.read_text(encoding="utf-8")
    assert isinstance(yaml.safe_load(conteudo), dict)
    # templates não podem conter caminhos das máquinas do autor
    assert "/students/" not in conteudo and "/mnt/d/" not in conteudo
    # segunda chamada não sobrescreve
    r2 = _rodar(sub, "--init", str(destino), *args)
    assert r2.returncode == 1


def test_yaml_posicional_e_config_divergentes(tmp_path):
    r = _rodar("comparar", str(tmp_path / "a.yaml"), "--config", str(tmp_path / "b.yaml"))
    assert r.returncode == 2
    assert "duas vezes" in r.stderr


def test_extrair_sem_yaml_falha_com_mensagem():
    r = _rodar("extrair")
    assert r.returncode == 2
    assert "informe o arquivo YAML" in r.stderr


def test_env_inexistente_aborta(tmp_path):
    yaml_ok = tmp_path / "cfg.yaml"
    _rodar("extrair", "--init", str(yaml_ok))
    r = _rodar("extrair", str(yaml_ok), "--env", str(tmp_path / "nao_existe.env"))
    assert r.returncode == 2
    assert "--env" in r.stdout


def _projeto_extracao(pasta, completa: bool):
    import pandas as pd
    (pasta / "entrada.csv").write_text("id,texto\nd1,Primeiro texto\nd2,Segundo texto\n", encoding="utf-8")
    cfg = {
        "modelo": {"caminho": "or:modelo/qualquer", "lora": ""},
        "geracao": {"max_tokens": 16},
        "entrada": {"arquivo": "./entrada.csv", "campo_chave": "id", "campo_texto": "texto"},
        "saida": {"arquivo": "./saidas/saida.parquet", "tipo_saida": "str"},
    }
    (pasta / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    if completa:
        (pasta / "saidas").mkdir()
        pd.DataFrame({"chave": ["d1", "d2"], "resumo": ['{"tempo": 1}'] * 2,
                      "resposta": ["r1", "r2"], "erro": ["", ""]}).to_parquet(pasta / "saidas" / "saida.parquet")
    return sorted(str(x.relative_to(pasta)) for x in pasta.rglob("*"))


@pytest.mark.parametrize("completa", [False, True])
def test_prompt_nao_grava_nada(tmp_path, completa):
    """--prompt não cria lock nem regenera resumo/gráficos (com ou sem itens pendentes)."""
    antes = _projeto_extracao(tmp_path, completa)
    r = _rodar("extrair", "cfg.yaml", "--prompt", cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    depois = sorted(str(x.relative_to(tmp_path)) for x in tmp_path.rglob("*"))
    assert depois == antes, f"arquivos criados: {set(depois) - set(antes)}"
    if completa:
        assert "Nenhum item pendente" in r.stdout
    else:
        assert "Primeiro texto" in r.stdout


def test_codigo_saida_pagamento_exposto():
    from lbds.extracao.batch import CODIGO_SAIDA_PAGAMENTO
    assert CODIGO_SAIDA_PAGAMENTO == 3


# ---------------------------------------------------------------------------
# Descoberta do .env
# ---------------------------------------------------------------------------

def test_localizar_env_ordem(tmp_path, monkeypatch):
    raiz = tmp_path / "raiz"
    pasta_yaml = raiz / "experimentos" / "exp1"
    pasta_yaml.mkdir(parents=True)
    (raiz / ".env").write_text("A=raiz\n")
    outro = tmp_path / "outro.env"
    outro.write_text("A=outro\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LBDS_ENV_FILE", raising=False)

    # busca ascendente a partir da pasta do YAML encontra o .env da raiz
    assert UtilEnv.localizar_env(pasta_yaml=str(pasta_yaml)) == str(raiz / ".env")
    # LBDS_ENV_FILE tem prioridade sobre a busca ascendente
    monkeypatch.setenv("LBDS_ENV_FILE", str(outro))
    assert UtilEnv.localizar_env(pasta_yaml=str(pasta_yaml)) == str(outro)
    # caminho explícito tem prioridade sobre tudo
    explicito = tmp_path / "explicito.env"
    explicito.write_text("A=explicito\n")
    assert UtilEnv.localizar_env(arquivo=str(explicito), pasta_yaml=str(pasta_yaml)) == str(explicito)
    # caminho explícito inexistente não cai na busca
    assert UtilEnv.localizar_env(arquivo=str(tmp_path / "x" / ".env")) is None


def test_carregar_env_sobrescreve_por_padrao(tmp_path, monkeypatch):
    arq = tmp_path / ".env"
    arq.write_text("LBDS_TESTE_VAR=do_arquivo\n")
    monkeypatch.setenv("LBDS_TESTE_VAR", "do_ambiente")
    assert UtilEnv.carregar_env(arquivo=str(arq), override=False)
    assert os.environ["LBDS_TESTE_VAR"] == "do_ambiente"
    assert UtilEnv.carregar_env(arquivo=str(arq))          # padrão: override=True
    assert os.environ["LBDS_TESTE_VAR"] == "do_arquivo"


# ---------------------------------------------------------------------------
# misc.pastas_base
# ---------------------------------------------------------------------------

def test_pastas_base(tmp_path):
    base = str(tmp_path)
    existe = tmp_path / "dados"
    existe.mkdir()
    # ausente: ""
    assert Util.resolver_pastas_base({}, base) == ("", [])
    # primeira existente (relativa ao YAML)
    ativa, _ = Util.resolver_pastas_base({"pastas_base": ["/nao/existe", "dados"]}, base)
    assert ativa == str(existe)
    # string única e sinônimo pasta_base
    assert Util.resolver_pastas_base({"pastas_base": "dados"}, base)[0] == str(existe)
    assert Util.resolver_pastas_base({"pasta_base": "dados"}, base)[0] == str(existe)
    # declarada e nenhuma existe: usa a pasta do YAML
    assert Util.resolver_pastas_base({"pastas_base": ["/nao/existe"]}, base)[0] == base
