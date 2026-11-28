# -*- coding: utf-8 -*-
"""A instalação base não pode carregar bibliotecas pesadas só por importar os módulos.

Roda em um interpretador novo para que imports de outros testes não interfiram.
"""
import subprocess
import sys

PESADOS = ["torch", "vllm", "bert_score", "sentence_transformers", "transformers"]

MODULOS = [
    "lbds",
    "lbds.core.util",
    "lbds.extracao.batch",
    "lbds.extracao.batch_view",
    "lbds.extracao.clientes_api",
    "lbds.comparacao.pipeline",
    "lbds.comparacao.json_analise",
    "lbds.comparacao.json_carga",
    "lbds.comparacao.bertscore",
    "lbds.comparacao.sbert",
    "lbds.comparacao.estatistica",
    "lbds.comparacao.bayesiana",
    "lbds.comparacao.baycomp_runner",
    "lbds.avaliacao.pipeline",
    "lbds.avaliacao.graficos",
]


def test_modulos_base_nao_carregam_bibliotecas_pesadas():
    codigo = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in MODULOS)
        + f"print('PESADOS=' + ','.join(m for m in {PESADOS!r} if m in sys.modules))\n"
    )
    saida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=300)
    assert saida.returncode == 0, saida.stderr
    linha = [l for l in saida.stdout.splitlines() if l.startswith("PESADOS=")][-1]
    carregados = linha.split("=", 1)[1]
    assert carregados == "", f"Bibliotecas pesadas carregadas no import: {carregados}"


def test_import_nao_altera_metodo_de_multiprocessing():
    """Importar o pacote não pode forçar 'spawn' globalmente (antigo util_bertscore_service)."""
    codigo = (
        "import multiprocessing as mp\n"
        "antes = mp.get_start_method(allow_none=True)\n"
        + "".join(f"import {m}\n" for m in MODULOS)
        + "print(antes == mp.get_start_method(allow_none=True))\n"
    )
    saida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=300)
    assert saida.returncode == 0, saida.stderr
    assert saida.stdout.strip().splitlines()[-1] == "True"
