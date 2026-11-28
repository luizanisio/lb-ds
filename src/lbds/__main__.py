# -*- coding: utf-8 -*-
"""Despachante: ``python -m lbds <extrair|comparar|avaliar> [argumentos]``."""

import sys

from lbds import __version__

_SUBCOMANDOS = {
    "extrair": ("lbds.extracao.batch", "Extração em lote (APIs remotas ou vLLM local)"),
    "comparar": ("lbds.comparacao.pipeline", "Comparação de extrações e estatística"),
    "avaliar": ("lbds.avaliacao.pipeline", "Validação Likert: juiz LLM × humanos"),
}


def _ajuda() -> str:
    linhas = ["uso: python -m lbds <subcomando> [argumentos]", "", "subcomandos:"]
    for nome, (_, descricao) in _SUBCOMANDOS.items():
        linhas.append(f"  {nome:<10} {descricao}")
    linhas += ["", "Use 'python -m lbds <subcomando> --help' para os argumentos de cada um."]
    return "\n".join(linhas)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_ajuda())
        return 0
    if argv[0] == "--version":
        print(f"lb-ds {__version__}")
        return 0
    nome = argv[0]
    if nome not in _SUBCOMANDOS:
        print(f"Subcomando desconhecido: {nome}\n\n{_ajuda()}", file=sys.stderr)
        return 2
    import importlib

    modulo = importlib.import_module(_SUBCOMANDOS[nome][0])
    sys.argv = [f"lbds {nome}"] + argv[1:]
    resultado = modulo.main(argv[1:])
    return resultado if isinstance(resultado, int) else 0


if __name__ == "__main__":
    sys.exit(main())
