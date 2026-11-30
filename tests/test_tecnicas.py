"""Rótulo da técnica na coluna ``tecnica`` do ``*.estatisticas.csv`` (ex.: SBERT não sai como ROUGE-2)."""

import pytest

from lbds.comparacao.json_analise import NOMES_TECNICAS, JsonAnalise, tecnica_da_metrica


@pytest.mark.parametrize("metrica, esperado", [
    ("(global)_rouge_F1", "ROUGE-L"),
    ("(global)_rouge2_P", "ROUGE-2"),
    ("(estrutura)_rouge1_R", "ROUGE-1"),
    ("resposta_bertscore_F1", "BERTScore"),
    ("(global)_levenshtein_SIM", "Levenshtein"),
    ("resposta_sbert_F1", "SBERT-Pequeno"),
    ("resposta_sbert_pequeno_F1", "SBERT-Pequeno"),
    ("resposta_sbert_medio_F1", "SBERT-Medio"),
    ("resposta_sbert_grande_P", "SBERT-Grande"),
    ("partes.nome_rouge_F1", "ROUGE-L"),
])
def test_tecnica_pelo_sufixo(metrica, esperado):
    assert tecnica_da_metrica(metrica) == esperado


def test_campo_com_nome_de_tecnica():
    # o campo "sbert_rouge2" não pode decidir a técnica: vale a que vem antes do sufixo
    assert tecnica_da_metrica("sbert_rouge2_bertscore_F1") == "BERTScore"


def test_sem_tecnica_retorna_vazio():
    assert tecnica_da_metrica("(global)_F1") == ""


def test_toda_metrica_valida_tem_rotulo():
    assert set(NOMES_TECNICAS) == JsonAnalise.METRICAS_VALIDAS
