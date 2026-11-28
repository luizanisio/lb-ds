# -*- coding: utf-8 -*-
"""Localização e leitura das chaves do arquivo .env — só biblioteca padrão.

Usado por ``lbds.core.util.UtilEnv`` e pelo verificador ``lbds-ambiente`` (que
precisa funcionar mesmo em ambientes com dependências faltando ou quebradas).
"""
import os
from typing import Callable, Optional, Set


def buscar_ascendente(pasta_inicial: str, nome: str) -> Optional[str]:
    """Procura `nome` em `pasta_inicial` e em cada pasta acima dela, até a raiz."""
    pasta = os.path.abspath(pasta_inicial)
    while True:
        candidato = os.path.join(pasta, nome)
        if os.path.isfile(candidato):
            return candidato
        pai = os.path.dirname(pasta)
        if pai == pasta:
            return None
        pasta = pai


def localizar_env(arquivo: str = ".env", pastas=None, pasta_yaml: str = None,
                  avisar: Callable[[str], None] = print) -> Optional[str]:
    """Localiza o arquivo .env, usando o primeiro encontrado nesta ordem:

    1. `arquivo` com caminho explícito (ex.: `--env /caminho/.env`);
    2. variável de ambiente `LBDS_ENV_FILE`;
    3. pastas informadas em `pastas` (na ordem da lista);
    4. busca ascendente a partir da pasta do YAML (`pasta_yaml`);
    5. busca ascendente a partir do diretório atual;
    6. `~/.config/lbds/.env`.
    """
    arquivo = arquivo or ".env"
    nome = os.path.basename(arquivo) or ".env"
    if os.path.dirname(arquivo):
        if os.path.isfile(arquivo):
            return os.path.abspath(arquivo)
        avisar(f"⚠️ Arquivo env informado não existe: {arquivo}")
        return None
    env_var = os.environ.get("LBDS_ENV_FILE", "").strip()
    if env_var:
        if os.path.isfile(env_var):
            return os.path.abspath(env_var)
        avisar(f"⚠️ LBDS_ENV_FILE aponta para arquivo inexistente: {env_var}")
    for pasta in (pastas or []):
        candidato = os.path.join(pasta, nome)
        if os.path.isfile(candidato):
            return os.path.abspath(candidato)
    if pasta_yaml:
        candidato = buscar_ascendente(pasta_yaml, nome)
        if candidato:
            return candidato
    candidato = buscar_ascendente(os.getcwd(), nome)
    if candidato:
        return candidato
    candidato = os.path.join(os.path.expanduser("~"), ".config", "lbds", nome)
    if os.path.isfile(candidato):
        return candidato
    return None


def ler_env(arquivo: str) -> dict:
    """Lê pares CHAVE=valor de um .env (formato simples, sem expandir variáveis).

    Os valores servem só para verificações internas (ex.: se uma pasta existe) e
    nunca devem ser exibidos.
    """
    pares = {}
    try:
        with open(arquivo, encoding="utf-8", errors="replace") as fp:
            for linha in fp:
                linha = linha.strip()
                if not linha or linha.startswith("#") or "=" not in linha:
                    continue
                if linha.startswith("export "):
                    linha = linha[len("export "):]
                chave, valor = linha.split("=", 1)
                valor = valor.strip()
                if len(valor) >= 2 and valor[0] == valor[-1] and valor[0] in ("'", '"'):
                    valor = valor[1:-1]
                pares[chave.strip()] = valor
    except OSError:
        pass
    return pares


def chaves_env(arquivo: str) -> Set[str]:
    """Só os nomes das variáveis definidas no .env."""
    return set(ler_env(arquivo))
