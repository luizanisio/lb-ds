# -*- coding: utf-8 -*-
import pytest


@pytest.fixture(autouse=True)
def _executar_em_pasta_temporaria(tmp_path, monkeypatch):
    """Cada teste roda em uma pasta temporária: saídas com caminho relativo
    (ex.: JsonAnaliseDataFrame grava em ./analises_json) não sujam o repositório."""
    monkeypatch.chdir(tmp_path)
