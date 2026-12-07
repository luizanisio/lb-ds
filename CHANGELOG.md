# Changelog

As versões seguem o [versionamento semântico](https://semver.org/lang/pt-BR/). Para reproduzir
resultados publicados, fixe a versão exata (`lb-ds==X.Y.Z`).

## [0.2.1] — 2026-12-07

Ajustes vindos do teste de reprodução do artigo SAC 2027 (WSL Debian, RTX 3060).

### Adicionado
- `lbds-ambiente --constraints [ARQUIVO]`: grava as versões testadas (`VERSOES_TESTADAS`) no
  formato do `pip -c`. Sem restrições, `pip install "lb-ds[completo]"` trazia vLLM, torch e pandas
  mais novos que os validados. As 22 versões bastam para o pip resolver o stack do artigo
  (torch 2.10.0+cu128, vLLM 0.18.1, numpy 2.2.6).

### Alterado
- `lbds-extrair --prompt`: modelo local ou adaptador LoRA ausentes (protocolo ainda não treinado)
  viram aviso; o prompt preenchido é exibido sem o chat template. A extração continua exigindo o
  modelo.
- `lbds-treinar --datasets`: "Eval Global" dispensado (etapas com os mesmos IDs de validação)
  aparece como informação (ℹ), não mais com ❌.

### Corrigido
- `lbds-ambiente --extras todos` (e `completo`) exigia também o extra `[dev]` (pytest) e falhava
  em ambientes de uso; o `[dev]` agora só é exigido por nome.

## [0.2.0] — 2026-11-30

### Adicionado
- **Treinamento de LLMs** (`lbds.treinamento`), incorporado do projeto
  [`llms`](https://github.com/luizanisio/llms) (código anterior na tag `pre-lbds-treino` daquele
  repositório): LoRA/QLoRA e Full FT com HF Transformers + PEFT + TRL, curriculum em etapas,
  descongelamento progressivo, modo fusão, checkpoints e retomada, relatórios e gráficos do treino.
- `lbds-treinar` (`python -m lbds treinar`): treino, `--datasets` (dry-run), `--reset`, `--dicas`,
  `--graficos`, `--validar`, `--corrigir`, `--criar-exemplo` e `--consolidar-graficos`.
- `lbds-predizer` (`python -m lbds predizer`): `--info`, `--stats`, `--predict*`, `--modelo`,
  `--merge` e `--engine hf|vllm|ollama`.
- `lbds-extrair --revisar [CAMINHO] [--detalhes]`: resumo das saídas `.parquet` por protocolo e
  `RESUMO_EXTRACOES.md`.
- Extra `[treino]` (transformers, peft, trl, datasets, accelerate, bitsandbytes, tiktoken). Não
  instala o PyTorch: instale antes a build com CUDA adequada à GPU.
- `lbds-ambiente --extras treino`: pacotes do treino, GPU (memória e compute capability), backends
  SDPA e variáveis do treino; liger-kernel, flash-attn e triton aparecem como recomendados (aviso,
  não erro).
- Documentação: `docs/treinamento.md`, `docs/treinamento_unfreeze_fusao.md` e
  `docs/treinamento_ollama.md`.

### Corrigido
- Retomada do curriculum depois de uma falha ou de uma queda do processo numa etapa a partir da
  segunda: os offsets acumulados (épocas, instâncias e tokens) eram perdidos, e a contagem desses
  eixos recomeçava do zero nos gráficos e relatórios. Não afetava o otimizador nem os modelos.

### Verificação
- Paridade com o código da tag `pre-lbds-treino` (RTX 3060, puil-mini com Qwen2.5-0.5B-Instruct):
  `--datasets`, `--info` e `--graficos` idênticos; `eval_loss` idêntico nos treinos Full FT e dentro
  do ruído medido nos de LoRA em 4 bits; predição com vLLM idêntica; merge com `.safetensors`
  idênticos. Testes CPU-only em `tests/test_treinamento*.py`.

## [0.1.1] — 2026-11-29

### Corrigido
- Coluna `tecnica` do `*.estatisticas.csv` (e aba "Estatísticas" do Excel): as métricas SBERT
  apareciam rotuladas como ROUGE-2. Os valores numéricos sempre estiveram certos.

## [0.1.0] — 2026-11-29

- Primeira versão publicada: `lbds-extrair`, `lbds-comparar`, `lbds-avaliar`, `lbds-ambiente` e
  `lbds-exemplos`, extraídos do projeto [`llms`](https://github.com/luizanisio/llms) (código
  anterior na tag `pre-lbds` daquele repositório).
