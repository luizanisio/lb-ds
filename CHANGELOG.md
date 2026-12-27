# Changelog

As versões seguem o [versionamento semântico](https://semver.org/lang/pt-BR/). Para reproduzir
resultados publicados, fixe a versão exata (`lb-ds==X.Y.Z`).

## [0.3.1] — 2026-12-27

Correções na retomada de treinos interrompidos. Treinos sem interrupção não são afetados.

### Corrigido
- **Retomada depois de uma queda no início de uma etapa: a etapa era pulada, em parte ou inteira.** Se o
  processo caía antes do primeiro checkpoint da etapa, a retomada usava o da etapa anterior, e os steps
  dele eram descontados da etapa nova. Não havia erro: o log informava sucesso.
  - **São afetados os treinos com curriculum segmentado, em qualquer combinação de LoRA e Full, que caíram
    logo após a troca de etapa e foram retomados.** Também os treinos concluídos que ganharam uma etapa
    nova no YAML, quando a etapa anterior ainda tinha checkpoint. A exceção é a etapa que segue um LoRA
    mesclado pela 0.3.0, que já recusava esses checkpoints. Etapa única e modo fusão não são afetados.
  - Como identificar: em `curriculum_metrics.jsonl`, etapa com `etapa_inicio` repetido e `train_loss` 0 ou
    tempo menor que o esperado. Para confirmar: `docs/treinamento.md`, seção "Treinos retomados com versões
    até a 0.3.0".
  - Agora cada checkpoint registra a etapa dele em `etapa.json`, e a retomada só usa os da etapa atual. Sem
    nenhum, a etapa é refeita do início, com aviso. Treinos iniciados com a 0.3.0 podem ser retomados: nos
    checkpoints sem `etapa.json`, a etapa é conferida pelo step.
- **Duas ou mais etapas acrescentadas de uma vez a um treino concluído: só a última era treinada.** As
  intermediárias eram puladas sem aviso. Agora o treino continua na primeira etapa acrescentada. São
  afetados os treinos estendidos dessa forma: em `curriculum_metrics.jsonl`, falta o `etapa_inicio` das
  etapas intermediárias.
- **Treino concluído e estendido com mais épocas: custo contado em dobro.** Quando a última etapa continuava
  do checkpoint dela, os steps, épocas, instâncias e tokens já feitos eram somados de novo (6 steps
  estendidos para 12 apareciam como 18), também nos nomes dos checkpoints, nas curvas e nos gráficos
  `custo_*`. O treino executado e o modelo estavam certos. São afetados só os treinos estendidos dessa
  forma; os arquivos já gravados não são atualizados.
- **Melhor checkpoint perdido na retomada.** Se o checkpoint usado na retomada era o melhor até ali e nada
  melhorava depois, o modelo salvo era o do último step, e não o melhor. O log mostrava "Could not locate
  the best model". **São afetados os treinos retomados nessa situação, inclusive de etapa única e no modo
  fusão.** O caminho passa a ser corrigido ao gravar e, nos checkpoints já existentes, ao retomar.
- Queda entre salvar o modelo e marcar a etapa como concluída: com o LoRA já mesclado ou sem checkpoints, a
  etapa era treinada de novo sobre o próprio resultado. Agora ela é dada como concluída ou, se não for
  possível saber de que etapa é o modelo salvo, o treino para com erro.
- Falha ao carregar o checkpoint, ou qualquer erro no treino retomado: a etapa recomeçava com o modelo que
  estava em memória, talvez já alterado. Agora o treino para com o erro.
- Checkpoint incompleto: a retomada desistia de todos. Agora tenta o anterior da mesma etapa.
- Etapa refeita com checkpoints de outra tentativa no disco: os novos não eram renomeados, e o melhor modelo
  podia ser carregado da tentativa anterior. Os antigos agora vão para `chkpt/recusados/`.
- Retomada de etapa LoRA que segue outra LoRA, em pipeline misto com `full_com_sdpa: true` e sem o pacote
  flash-attn: o adaptador era mesclado antes da hora e os checkpoints da etapa eram recusados.
- Retomada no meio de uma etapa a partir da segunda: os registros de `training_metrics.jsonl` anteriores ao
  checkpoint eram apagados, e com eles o custo do melhor checkpoint, se fosse um desses.
- Se o modelo da pasta de saída não abre, uma etapa que parte dele para com erro. Antes partia do modelo base.
- `--reset` limpa o estado do treino mesmo que o modelo e os checkpoints já tenham sido apagados à mão.

### Adicionado
- `modelo_salvo.json` na pasta do modelo: que etapa o gravou e se a gravação terminou.
- O log informa o checkpoint usado na retomada e o motivo de cada recusa.

## [0.3.0] — 2026-12-27

Correções no treino com etapas LoRA e Full no mesmo curriculum e no custo do modelo salvo.

### Corrigido
- **Treino com etapas LoRA e Full no mesmo curriculum: o LoRA não era incorporado ao modelo salvo.** O PEFT
  gravava só o adaptador, que era removido em seguida, e o log informava o merge como feito.
  - LoRA → Full: a etapa Full partia dos pesos anteriores ao LoRA (o modelo base, se não houve Full antes).
  - Full → LoRA: o modelo salvo, e portanto o avaliado, era o da última etapa Full.
  - **Modelos desses pipelines treinados até a 0.2.1 são afetados**, assim como os scores e custos obtidos com
    eles. Treinos só LoRA ou só Full não são. Como identificar e recuperar: `docs/treinamento.md`, seção
    "Transições Curriculum".

  O que muda no treino desses pipelines:
  - no fim de cada sequência de etapas LoRA, o LoRA é somado aos pesos base lidos do disco em 16 bits, sem
    requantização. O treino para com erro se alguma camada não for aplicada;
  - o modelo mesclado é gravado na precisão do modelo base (bf16), e deltas muito pequenos se perdem em
    parte no arredondamento. Com `nbits: 4`, o eval das etapas LoRA roda sobre a base em 4 bits e não mede
    o modelo mesclado. Limites e medição em `docs/treinamento.md`;
  - em pipelines que terminam em LoRA, o modelo mesclado é recarregado em 16 bits e avaliado no fim do
    treino. O valor fica em `metrics_summary.json` (`eval_loss_mesclado`) e em `RESUMO_TREINO.md`, e não
    entra nas curvas nem no custo. Custa uma carga do modelo e um eval a mais;
  - uma etapa Full depois de LoRA sempre recarrega o modelo mesclado;
  - novo arquivo `lora_mesclado.json` na pasta do modelo, com o último checkpoint cujo LoRA já está nos
    pesos. A retomada não usa esses checkpoints, para não aplicar o adaptador em dobro, e para com erro se
    um merge foi interrompido durante a troca dos arquivos. `--reset` remove o arquivo;
  - o merge precisa de espaço em disco para mais uma cópia do modelo;
  - o modelo em memória deixa de ser alterado pelo merge em 4 bits: o eval loss final passa a coincidir com
    o do melhor checkpoint, e etapas LoRA seguidas podem ter pequenas diferenças em relação à 0.2.1.
- `lbds-comparar`, gráficos e tabelas `custo_*`: o custo (tokens e instâncias) e o eval loss passam a ser
  os do checkpoint do **modelo salvo**, que é o avaliado: o melhor da última etapa. Antes usavam o menor
  eval loss do treino inteiro. O que muda:
  - quando esse mínimo ficava numa etapa anterior, o custo saía subestimado;
  - quando ficava na última etapa, mas em outro checkpoint, o custo podia sair acima ou abaixo do correto
    (a validação da etapa, e não a global, escolhe o checkpoint);
  - em empates no arredondamento do eval loss, inclusive em treinos de etapa única, vale o checkpoint
    registrado em `metrics_summary.json`;
  - em treino interrompido na última etapa, o custo é o do modelo em disco, ainda o da etapa anterior;
  - se a última etapa não tem validação, o custo vai até o último step; sem eval loss nesse ponto, a
    tabela mostra "—".

  Os scores não mudam. Para atualizar uma comparação pronta, basta
  `lbds-comparar --config <yaml> --graficos`. Os `custo_*` do artigo SAC 2027 foram gerados com o cálculo
  anterior (até a 0.2.1).
- `RESUMO_TREINO.md` e relatório do treino, em curriculum com várias etapas em sequência: o percentual e a
  época do melhor checkpoint dividiam o step do treino inteiro pelos steps só da última etapa (ex.: "3444
  de 1722 (200.0% do treino)"). Agora usam o total do treino ("3444 de 3446 (99.9% do treino)"). Épocas e
  steps totais também passam a ser os do treino, com os da etapa entre parênteses. `metrics_summary.json`
  ganha `step_offset` e `epoch_offset`, o acumulado das etapas anteriores. Os arquivos já gravados não são
  atualizados.
- `lbds-comparar`: título e eixos dos gráficos `treinamento_eval_loss*` ficavam em português com
  `linguagem_graficos: en` (o padrão).

### Alterado
- Rótulos do menor loss, que pode não ser o do modelo salvo em curriculum segmentado. Os valores não mudam:
  - `lbds-comparar`, gráficos `treinamento_*_loss*`: a legenda identifica o losango como o menor loss da
    curva;
  - gráficos do treino: "Melhor global" passa a "Menor eval loss do treino";
  - relatório estatístico do treino: a seção "Melhor Checkpoint" passa a "Menor eval_loss do treino" e, em
    curriculum segmentado, indica onde está registrado o checkpoint salvo.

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
