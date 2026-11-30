# -*- coding: utf-8 -*-
"""Pipeline de treinamento de LLMs (LoRA/QLoRA, Full FT, curriculum, unfreeze e fusão).

CLIs:
    lbds-treinar   treino, dry-run de datasets, gráficos e consolidação de gráficos
    lbds-predizer  informações, estatísticas, predições e merge LoRA + base

Este pacote não importa nada pesado: o motor (``lbds.treinamento.trainer``) e o
carregamento de modelos (``model_loader``, ``chat_templates``) só são importados sob
demanda e exigem o stack de treino (PyTorch com CUDA e ``pip install "lb-ds[treino]"``).
"""

import importlib.util

#: Pacotes sem os quais o motor de treino não importa.
PACOTES_STACK_TREINO = ("torch", "transformers", "peft", "trl", "datasets")


def _instalado(pacote: str) -> bool:
    """True se o pacote é localizável; um pacote quebrado (find_spec com erro) conta como ausente."""
    try:
        return importlib.util.find_spec(pacote) is not None
    except (ImportError, ValueError):
        return False


def exigir_stack_treino() -> None:
    """Lança ImportError com instruções quando falta algum pacote do stack de treino.

    As CLIs capturam o erro e mostram a mensagem com a sugestão de ``lbds-ambiente``;
    quem usa a API Python recebe a exceção.
    """
    faltando = [pacote for pacote in PACOTES_STACK_TREINO if not _instalado(pacote)]
    if faltando:
        raise ImportError(
            f"O treinamento do lb-ds requer os pacotes: {', '.join(faltando)}. "
            'Instale o PyTorch com CUDA e depois: pip install "lb-ds[treino]". '
            "Verifique o ambiente com: lbds-ambiente --extras treino"
        )
