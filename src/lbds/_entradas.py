# -*- coding: utf-8 -*-
"""Pontos de entrada das CLIs (console scripts).

Importam o módulo de cada ferramenta só na execução: se faltar uma dependência ou
houver um pacote quebrado, a mensagem orienta a rodar ``lbds-ambiente`` em vez de
mostrar só o traceback do import.
"""
import importlib
import sys

CODIGO_DEPENDENCIA = 4  # 3 é usado pelo lbds-extrair (falta de crédito na API)


def executar(modulo: str, argv=None):
    try:
        alvo = importlib.import_module(modulo)
    except ImportError as e:
        print(f"❌ Não foi possível carregar o lb-ds: {e}", file=sys.stderr)
        print("   Verifique o ambiente com: lbds-ambiente   (ou: python -m lbds ambiente)", file=sys.stderr)
        return CODIGO_DEPENDENCIA
    resultado = alvo.main(argv)
    return resultado if isinstance(resultado, int) else 0


def comparar():
    sys.exit(executar("lbds.comparacao.pipeline"))


def extrair():
    sys.exit(executar("lbds.extracao.batch"))


def treinar():
    sys.exit(executar("lbds.treinamento.cli"))


def predizer():
    sys.exit(executar("lbds.treinamento.avaliar"))


def avaliar():
    sys.exit(executar("lbds.avaliacao.pipeline"))


def ambiente():
    from lbds.ambiente import main
    sys.exit(main())


def exemplos():
    sys.exit(executar("lbds.exemplos"))
