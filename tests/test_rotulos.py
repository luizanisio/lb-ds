"""Rótulo dono de uma coluna quando um rótulo é prefixo de outro (ex.: puil_lora × puil_lora_full)."""

import pytest

from lbds.comparacao.rotulos import rotulo_da_coluna

ROTULOS_PUIL = ["Gabarito", "puil_full", "puil_lora", "puil_lora_full", "puil_lora_etapas"]


@pytest.mark.parametrize("coluna, esperado", [
    ("puil_lora_(global)_rouge_F1", "puil_lora"),
    ("puil_lora_full_(global)_rouge_F1", "puil_lora_full"),
    ("puil_lora_etapas_resposta_bertscore_P", "puil_lora_etapas"),
    ("puil_full_SEG", "puil_full"),
    ("Gabarito_resposta", "Gabarito"),
    ("outro_modelo_F1", None),
    ("puil_lora", None),  # sem "_<resto>" não é coluna de métrica
])
def test_rotulo_mais_longo_vence(coluna, esperado):
    assert rotulo_da_coluna(coluna, ROTULOS_PUIL) == esperado


def test_ordem_dos_rotulos_nao_importa():
    assert rotulo_da_coluna("puil_lora_full_x_F1", list(reversed(ROTULOS_PUIL))) == "puil_lora_full"


@pytest.mark.parametrize("coluna, esperado", [
    ("b_x_F1", "b"), ("b16_x_F1", "b16"), ("b16r8_x_F1", "b16r8"),
    ("d1_x_F1", "d1"), ("d1a_x_F1", "d1a"), ("d10_x_F1", "d10"),
])
def test_rotulos_dos_protocolos_sem_colisao(coluna, esperado):
    assert rotulo_da_coluna(coluna, ["b", "b16", "b16r8", "d1", "d1a", "d10"]) == esperado
