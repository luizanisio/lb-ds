# -*- coding: utf-8 -*-
"""Despachante: ``python -m lbds <extrair|comparar|treinar|predizer|avaliar|ambiente|exemplos> [argumentos]``."""

import sys

from lbds import __version__

_SUBCOMANDOS = {
    "extrair": ("lbds.extracao.batch", "Extração em lote (APIs remotas ou vLLM local)"),
    "comparar": ("lbds.comparacao.pipeline", "Comparação de extrações e estatística"),
    "treinar": ("lbds.treinamento.cli", "Treinamento de LLMs (LoRA/QLoRA, Full FT, curriculum)"),
    "predizer": ("lbds.treinamento.avaliar", "Informações, predições e merge de modelos treinados"),
    "avaliar": ("lbds.avaliacao.pipeline", "Validação Likert: juiz LLM × humanos"),
    "ambiente": ("lbds.ambiente", "Verifica pacotes, GPU e variáveis de ambiente"),
    "exemplos": ("lbds.exemplos", "Baixa a pasta de exemplos do GitHub"),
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
    from lbds._entradas import executar

    sys.argv = [f"lbds {nome}"] + argv[1:]
    return executar(_SUBCOMANDOS[nome][0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
