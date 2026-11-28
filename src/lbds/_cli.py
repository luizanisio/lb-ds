# -*- coding: utf-8 -*-
"""Utilitários comuns das CLIs do lb-ds (argumentos, .env, templates)."""

import argparse
import os
import sys
from typing import Optional

from lbds import __version__, versao_completa


def adicionar_args_comuns(parser: argparse.ArgumentParser, com_config: bool = True) -> None:
    """Adiciona YAML posicional (opcional), --env e --version ao parser.

    O YAML pode ser passado como argumento posicional ou via ``--config``
    (que deve ser declarado pela própria CLI, mantendo o nome de destino original).
    """
    if com_config:
        parser.add_argument(
            "config_posicional", nargs="?", default=None, metavar="CONFIG",
            help="Arquivo YAML de configuração (equivalente a --config)",
        )
    parser.add_argument(
        "--env", dest="env_file", default=None, metavar="ARQUIVO",
        help="Arquivo .env a carregar (padrão: LBDS_ENV_FILE ou busca ascendente "
             "a partir da pasta do YAML e do diretório atual)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")


def resolver_config(parser: argparse.ArgumentParser, args, destino: str = "config") -> Optional[str]:
    """Une o YAML posicional e o ``--config`` (o mesmo arquivo pode vir pelos dois)."""
    via_flag = getattr(args, destino, None)
    posicional = getattr(args, "config_posicional", None)
    if via_flag and posicional and os.path.abspath(via_flag) != os.path.abspath(posicional):
        parser.error(f"YAML informado duas vezes com valores diferentes: '{posicional}' e --config '{via_flag}'")
    valor = via_flag or posicional
    setattr(args, destino, valor)
    return valor


def carregar_env_cli(env_file: Optional[str] = None, caminho_yaml: Optional[str] = None) -> bool:
    """Carrega o .env da execução (uma vez), considerando --env e a pasta do YAML."""
    from lbds.core.util import UtilEnv

    pasta_yaml = os.path.dirname(os.path.abspath(caminho_yaml)) if caminho_yaml else None
    if env_file and not os.path.isfile(env_file):
        print(f"❌ Arquivo informado em --env não existe: {env_file}")
        sys.exit(2)
    if env_file:
        return UtilEnv.carregar_env(arquivo=os.path.abspath(env_file))
    return UtilEnv.carregar_env(pasta_yaml=pasta_yaml)


def escrever_template(caminho: str, conteudo: str) -> int:
    """Grava um YAML de exemplo (``--init``) sem sobrescrever arquivo existente.

    Returns:
        Código de saída (0 = criado, 1 = já existia).
    """
    if not caminho.lower().endswith((".yaml", ".yml")):
        caminho += ".yaml"
    if os.path.exists(caminho):
        print(f"⚠️  O arquivo {caminho} já existe. Nada foi alterado.")
        return 1
    pasta = os.path.dirname(os.path.abspath(caminho))
    os.makedirs(pasta, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as fp:
        fp.write(conteudo.strip() + "\n")
    print(f"✅ Template criado: {caminho}")
    return 0


def imprimir_versao(nome_cli: str) -> None:
    """Registra no console (e no log de execução, quando houver) a versão em uso."""
    print(f"ℹ️  {nome_cli} — lb-ds {versao_completa()} | Python {sys.version.split()[0]}")
