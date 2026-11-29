"""Identificação do rótulo (modelo) dono de uma coluna de resultados.

As colunas de resultados seguem o formato ``<rotulo>_<resto>`` (ex.: ``puil_lora_(global)_rouge_F1``).
Como um rótulo pode ser prefixo de outro seguido de ``_`` (``puil_lora`` e ``puil_lora_full``),
um simples ``col.startswith(rotulo + '_')`` atribui as colunas de ``puil_lora_full`` também a
``puil_lora``. A regra correta é: a coluna pertence ao rótulo MAIS LONGO que casar.
"""

from typing import Iterable, Optional


def rotulo_da_coluna(coluna: str, rotulos: Iterable[str]) -> Optional[str]:
    """Retorna o rótulo dono de ``coluna`` (o mais longo que casa com ``<rotulo>_``) ou None."""
    melhor = None
    for rotulo in rotulos:
        if rotulo and coluna.startswith(f"{rotulo}_") and (melhor is None or len(rotulo) > len(melhor)):
            melhor = rotulo
    return melhor
