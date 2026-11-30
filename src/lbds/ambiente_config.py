# -*- coding: utf-8 -*-
"""Configuração do verificador ``lbds-ambiente``.

Os PACOTES e as VERSÕES MÍNIMAS vêm do ``pyproject.toml`` (dependências da base e
de cada extra). Para incluir um pacote ou mudar uma versão mínima, edite só o
``pyproject.toml``. Este arquivo guarda apenas o que o pyproject não expressa:

* ``NOMES_IMPORT``: nome usado no ``import`` quando difere do nome no PyPI;
* ``VERSOES_TESTADAS``: versões com que o pacote foi validado (informativo);
* ``DICAS``: orientação extra exibida quando o pacote falta ou falha;
* ``PACOTES_IMPLICITOS``: pacotes que um extra usa sem declarar no pyproject
  (ex.: torch, trazido pelo bert-score ou pelo vLLM);
* ``PACOTES_RECOMENDADOS``: pacotes opcionais de um extra (a falta gera aviso, não erro);
* ``VARIAVEIS``: variáveis de ambiente verificadas (só presença, nunca o valor).

Só biblioteca padrão: este módulo é lido mesmo em ambientes quebrados.
"""

#: nome no PyPI (normalizado: minúsculas, "-") -> nome do módulo importável
NOMES_IMPORT = {
    "pyyaml": "yaml",
    "python-levenshtein": "Levenshtein",
    "scikit-learn": "sklearn",
    "scikit-posthocs": "scikit_posthocs",
    "rouge-score": "rouge_score",
    "python-dotenv": "dotenv",
    "adjusttext": "adjustText",
    "bert-score": "bert_score",
    "sentence-transformers": "sentence_transformers",
    "liger-kernel": "liger_kernel",
    "flash-attn": "flash_attn",
    "huggingface-hub": "huggingface_hub",
    "hf-transfer": "hf_transfer",
}

#: versões com que o lb-ds foi validado (comparação informativa, não bloqueia)
VERSOES_TESTADAS = {
    "pandas": "2.3.3",
    "numpy": "2.2.6",
    "scipy": "1.17.1",
    "scikit-learn": "1.8.0",
    "statsmodels": "0.14.6",
    "scikit-posthocs": "0.14.0",
    "baycomp": "1.0.3",
    "matplotlib": "3.10.3",
    "rouge-score": "0.1.2",
    "bert-score": "0.3.13",
    "sentence-transformers": "5.3.0",
    "torch": "2.10.0",
    "transformers": "4.57.6",
    "vllm": "0.18.1",
    "peft": "0.19.1",
    "trl": "1.7.0",
    "datasets": "5.0.1",
    "accelerate": "1.14.0",
    "bitsandbytes": "0.49.2",
    "tiktoken": "0.9.0",
    "liger-kernel": "0.8.0",
    "triton": "3.6.0",
}

#: orientação adicional por pacote
DICAS = {
    "torch": "Instale a versão de torch adequada à sua GPU/CUDA (https://pytorch.org) antes do extra.",
    "vllm": "O vLLM exige GPU NVIDIA e traz um torch fixo; em ambiente de treino já configurado, não instale o extra.",
    "bert-score": "Métricas BERTScore. Os modelos são baixados do HuggingFace na primeira execução.",
    "sentence-transformers": "Métricas SBERT. Os modelos são baixados do HuggingFace na primeira execução.",
    "bitsandbytes": "Quantização 4/8 bits (QLoRA); requer GPU NVIDIA.",
    "liger-kernel": "Recomendado (liger_kernel: true nos YAMLs): fused CE + RoPE + RMSNorm, ~40% menos "
                    "VRAM de pico. Com liger_kernel: true e o pacote ausente, o treino para. "
                    "pip install liger-kernel",
    "flash-attn": "Opcional: sem ele, flash_attention_2: true usa SDPA no Full FT (com full_com_sdpa: true) "
                  "e atenção eager no LoRA (SDPA com LoRA em bf16 gera NaN no H100). "
                  "Para compilar o pacote (~60-90 min): "
                  'TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=1 pip install flash-attn --no-build-isolation',
    "triton": "Usado pelo liger-kernel; no Linux vem com o torch.",
}

#: extra -> pacotes usados por ele sem declaração direta no pyproject
PACOTES_IMPLICITOS = {
    "bert": ["torch", "transformers"],
    "vllm": ["torch"],
    "treino": ["torch"],
}

#: extra -> pacotes opcionais que melhoram o extra; a falta gera aviso, nunca erro
PACOTES_RECOMENDADOS = {
    "treino": ["liger-kernel", "flash-attn", "triton"],
}

#: pacotes cujo import é lento ou pesado: testados com tempo limite maior
IMPORTS_PESADOS = {"torch", "transformers", "vllm", "bert_score", "sentence_transformers",
                   "trl", "peft", "datasets", "accelerate", "bitsandbytes", "liger_kernel", "flash_attn"}

#: tempo limite (s) do teste de import de cada pacote
TIMEOUT_IMPORT = 60
TIMEOUT_IMPORT_PESADO = 300

#: variáveis verificadas: (grupo, [(nome, descrição, é_pasta)])
VARIAVEIS = [
    ("APIs remotas (lbds-extrair)", [
        ("PESSOAL_OPENROUTER_API_KEY", "prefixo or: (OpenRouter)", False),
        ("PESSOAL_TOGETHER_API_KEY", "prefixo tg: (Together)", False),
        ("PESSOAL_MARITACA_API_KEY", "prefixo mt: (Maritaca)", False),
        ("OA_KEY", "prefixo oa: (serviço OpenAIA)", False),
        ("VLLM_URL", "prefixo vl: (servidor vLLM/OpenAI-compatível)", False),
        ("PESSOAL_OPENAI_API_KEY", "get_resposta() com modelos OpenAI (biblioteca)", False),
    ]),
    ("Modelos e métricas neurais", [
        ("HF_HOME", "cache de modelos do HuggingFace", True),
        ("HF_TOKEN", "modelos restritos do HuggingFace", False),
        ("BERTSCORE_DEVICE", "auto | cuda | cpu (padrão: auto)", False),
    ]),
    ("Treinamento (lbds-treinar, lbds-predizer)", [
        ("CUDA_VISIBLE_DEVICES", "GPUs usadas (padrão: todas as visíveis)", False),
        ("TREINAR_LOG_LEVEL", "nível de log do treino (DEBUG, INFO, WARNING, ERROR)", False),
        ("TIKTOKEN_CACHE_DIR", "cache offline do tiktoken (contagem de tokens nos relatórios)", True),
        ("HF_HUB_ENABLE_HF_TRANSFER", "downloads do HuggingFace com hf_transfer", False),
    ]),
    ("lb-ds", [
        ("LBDS_ENV_FILE", "arquivo .env explícito", False),
    ]),
]
