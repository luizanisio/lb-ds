# -*- coding: utf-8 -*-
"""lb-ds — extração estruturada em lote, comparação multi-métrica de JSONs e
validação de juízes LLM contra avaliadores humanos.

Ferramentas de linha de comando:
    lbds-extrair   extração em lote via APIs remotas ou vLLM local
    lbds-comparar  comparação de extrações, estatística frequentista e bayesiana
    lbds-treinar   treinamento de LLMs (LoRA/QLoRA, Full FT, curriculum, fusão)
    lbds-predizer  informações, predições e merge de modelos treinados
    lbds-avaliar   validação de avaliações Likert (juiz LLM × humanos)
    lbds-ambiente  verifica pacotes, GPU/CUDA e variáveis de ambiente
    lbds-exemplos  baixa a pasta de exemplos do GitHub (sem git clone)

Também disponíveis como ``python -m lbds <extrair|comparar|treinar|predizer|avaliar|ambiente|exemplos>``.

Extraído do projeto https://github.com/luizanisio/llms (ver README).
"""

__version__ = "0.2.1"

__all__ = ["__version__", "versao_completa"]


def versao_completa() -> str:
    """Versão do pacote e, quando instalado a partir de um clone git, o commit.

    Ex.: ``0.1.0`` (instalação normal) ou ``0.1.0+g1a2b3c4`` (modo editável).
    Usada para registrar nos relatórios qual código gerou as saídas.
    """
    import os
    import subprocess

    pasta = os.path.dirname(os.path.abspath(__file__))
    try:
        saida = subprocess.run(
            ["git", "-C", pasta, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if saida.returncode == 0 and saida.stdout.strip():
            sujo = subprocess.run(
                ["git", "-C", pasta, "status", "--porcelain", "--", "."],
                capture_output=True, text=True, timeout=5,
            )
            marca = ".dirty" if sujo.returncode == 0 and sujo.stdout.strip() else ""
            return f"{__version__}+g{saida.stdout.strip()}{marca}"
    except Exception:
        pass
    return __version__
