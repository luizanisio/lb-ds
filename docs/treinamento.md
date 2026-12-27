# Treinamento e predição (`lbds-treinar` e `lbds-predizer`)

O subpacote `lbds.treinamento` faz o ajuste fino supervisionado (SFT) de LLMs com HuggingFace
Transformers, PEFT e TRL e gera as predições do modelo treinado. Cada treino é descrito por um
YAML, lido pelas duas CLIs:

- `lbds-treinar`: treino e retomada, validação do YAML, relatório dos datasets (dry-run) e
  gráficos do treino;
- `lbds-predizer`: informações e estatísticas do treino, predições com Transformers, vLLM ou
  Ollama e merge do LoRA com o modelo base.

## 🎯 O que o treinamento cobre
- **Curriculum em etapas**: `curriculum.divisao` é uma lista de etapas, cada uma com o seu
  arquivo de divisão, o tipo de ajuste e o critério de avanço (número de épocas e, opcionalmente,
  um `eval_loss` alvo).
- **LoRA/QLoRA e Full FT**, que podem se alternar entre etapas (seção *Transições Curriculum*,
  abaixo), e descongelamento progressivo de camadas em etapas `full` (seção *Descongelamento
  Progressivo* e [`treinamento_unfreeze_fusao.md`](treinamento_unfreeze_fusao.md)).
- **Retomada**: o estado do curriculum (`curriculum_state.json`) e os checkpoints do HF Trainer
  (`chkpt/`) permitem continuar um treino interrompido na etapa em que parou. Um treino já
  concluído não é estendido, a menos que o YAML ganhe uma etapa ou mais épocas (ou que se use
  `--reset`).
- **Dados criptografados**: textos de entrada, template de prompt e respostas esperadas podem
  estar criptografados com Fernet e são descriptografados na carga, com a chave lida da variável
  de ambiente indicada em `misc.env_chave_criptografia`. Se a variável não existir ou estiver
  vazia, a carga do YAML falha antes de o treino começar.
- **Predição** com três motores (`--engine hf|vllm|ollama`): Transformers, vLLM (em lote) ou a
  API local do Ollama. Itens já exportados são pulados, o que permite completar uma exportação
  interrompida.

## 📦 Instalação
O treino exige GPU NVIDIA e o stack do extra `[treino]`. Instale **antes** o PyTorch com CUDA, para o pip não trocá-lo por uma build CPU:
```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install "lb-ds[treino]"       # ou "lb-ds[completo]", para treinar e extrair com o vLLM no mesmo ambiente
pip install liger-kernel          # recomendado (liger_kernel: true nos YAMLs)
lbds-ambiente --extras treino     # confere pacotes, GPU, SDPA e variáveis
```
Fixe a versão do torch quando o ambiente também tiver o vLLM (extra `[vllm]` ou `[completo]`): cada versão do vLLM exige uma versão exata do torch (o vLLM 0.18.1, com que o lb-ds foi validado, exige `torch==2.10.0`). Com o torch sem versão, o pip instala o mais recente e depois o troca pela versão do vLLM, às vezes por uma build de outra variante de CUDA.
Para fixar de uma vez todo o stack com que o lb-ds foi validado (torch, vLLM, transformers, peft, trl, numpy, pandas...), use as versões testadas como restrições do pip (a partir da 0.2.1):
```bash
lbds-ambiente --constraints restricoes.txt
pip install "lb-ds[completo]" liger-kernel -c restricoes.txt --extra-index-url https://download.pytorch.org/whl/cu128
```
Sem o stack de treino, `lbds-treinar --treinar` e `lbds-predizer` param com uma mensagem que indica o que instalar. As ações leves (`--help`, `--datasets`, `--dicas`, `--graficos`, `--validar`, `--criar-exemplo` e `--consolidar-graficos`) não importam o PyTorch.

## 🛠️ Como executar
Sem argumentos, as duas CLIs abrem um menu para escolher o YAML e a ação. Com o YAML e uma ação, rodam direto:
```bash
# Menu interativo
lbds-treinar
lbds-predizer

# YAML de exemplo comentado (curriculum), para começar um experimento
lbds-treinar --criar-exemplo meu_config.yaml

# Conferência antes de treinar, sem carregar o modelo
lbds-treinar meu_config.yaml --validar     # valida o YAML e mostra o resumo da configuração
lbds-treinar meu_config.yaml --datasets    # instâncias e filtros de cada etapa (dry-run)

# Treinamento (retoma do último checkpoint, se houver)
lbds-treinar meu_config.yaml --treinar

# Relatório estatístico: tamanho das entradas e saídas por subset e gráficos do treino
lbds-predizer meu_config.yaml --stats

# Predições do subset de teste com o vLLM
lbds-predizer meu_config.yaml --predict --engine vllm

# Gráficos de vários treinos de um experimento:
# copia os PNGs de cada NomeModelo(<protocolo>)/treinamento/ para graficos/(<protocolo>)<arquivo>.png
lbds-treinar --consolidar-graficos ./treinos
```
O YAML pode ser passado como argumento posicional ou com `--config`, e o `.env` é procurado a partir da pasta do YAML e do diretório atual (ou informado com `--env`), como nas demais CLIs do lb-ds.

## ⚙️ Configuração (o arquivo YAML)
As chaves principais estão abaixo. `lbds-treinar --criar-exemplo` gera um YAML de exemplo comentado, e `lbds-treinar meu_config.yaml --dicas` acrescenta comentários de ajuda a um YAML existente.

- **`misc`**:
  - `pastas_base`: (Opcional) lista de pastas base (absolutas ou relativas ao YAML) para os caminhos relativos do arquivo (datasets, modelos, saídas). A primeira que existir é usada, o que permite rodar o mesmo YAML em máquinas diferentes.
  - `pastas_modelos`: (Opcional) pastas onde procurar o modelo base quando ele é local. Caminhos relativos partem da pasta base ativa (ou da pasta do YAML).
  - `env_chave_criptografia`: nome da variável de ambiente com a chave Fernet, quando há dados criptografados.

- **`modelo`**:
  - `base_model_name`: identificador no Hugging Face (ex: `Qwen/Qwen2.5-1.5B-Instruct`) ou caminho de um modelo local. O valor é procurado, nesta ordem, como caminho exato, na pasta do YAML, em cada pasta de `pastas_modelos` e na pasta base. Se não for encontrado em nenhum desses lugares, segue sem alteração para o Hugging Face. Por isso, um nome sem a organização (ex: `Qwen2.5-1.5B-Instruct`) só funciona se existir uma cópia local com esse nome. Para obtê-la:
    ```bash
    hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir modelos/Qwen2.5-1.5B-Instruct
    ```
    Use o nome completo (`Qwen/...`) quando quiser que o modelo seja baixado direto do Hub, sem cópia local.
  - `saida`: pasta do modelo treinado. Os checkpoints ficam em `chkpt/`, e os relatórios e gráficos na pasta de treinamento (ver `alias`).
  - `alias`: (Opcional) Alias descritivo do experimento (ex: `"Grupo01-MINI curriculum"`). Se preenchido, a pasta de relatórios e logs será nomeada `treinamento (<alias>)` em vez de `treinamento`, o que distingue as pastas de experimentos diferentes quando elas são reunidas para comparação. Se o alias for adicionado **depois** de um treinamento já iniciado, a pasta `treinamento` existente é **renomeada** para `treinamento (<alias>)` na próxima execução.
  - `ollama`, `ollama_base`, `ollama_url`: (Opcional) nomes do modelo treinado e do modelo base no Ollama e URL da API, usados por `lbds-predizer --engine ollama`.

- **`curriculum`**: dados e etapas do treino.
  - `saida`: respostas esperadas, usadas como alvo do treino. Obrigatória: `pasta` + `mascara` (um arquivo por id) ou `dataframe` (parquet) + `dataframe_col` + `dataframe_id`; `formato` é `json` ou `texto`.
  - `entrada`: textos de entrada (`pasta` + `mascara` ou `dataframe` + `dataframe_col` + `dataframe_id`), `prompt_template` e `tag_texto` (marcador do template substituído pelo texto).
    - `dataset_filtro`: (Opcional) Dicionário (em formato JSON inline no YAML) para filtrar os dados de entrada na memória antes do treinamento. Suporta operadores relacionais como prefixo do valor (`!=`, `>`, `>=`, `<`, `<=`, `=`). Ex: `{"fold": "!=12", "dificuldade": "facil", "ano": ">=2020"}`. Os registros de saída sem par na entrada filtrada são excluídos, e os ids do arquivo de divisão que ficaram fora do filtro são ignorados, sem erro de inconsistência.
  - **`divisao`**: lista das etapas do curriculum, na ordem de execução. Cada etapa aceita:
    - `arquivo`: CSV de divisão, com o id de cada documento e a coluna `alvo` (`treino`, `validacao` ou `teste`). É o CSV que o `lbds-comparar` grava em `divisoes/` (ver [`comparar_extracoes.md`](comparar_extracoes.md)).
    - `alias`: nome da etapa nos logs, relatórios e gráficos.
    - `dataset_filtro`: (Opcional) filtro aplicado aos dados da etapa (ex: `{"dificuldade": "facil"}`).
    - `tipo`: `lora` ou `full`. Etapas `full` carregam o modelo em 16 bits, independentemente de `treinamento.nbits`, porque o ajuste de todos os pesos exige float16/bfloat16. Ao passar para uma etapa `lora`, o modelo é recarregado com os pesos treinados e com os bits definidos no YAML (ex: 4 ou 8 bits).
    - `pace_epochs`: número mínimo de épocas da etapa. Se `pace_loss` estiver ativo, a etapa não termina antes desse mínimo.
    - `pace_epochs_max`: (Opcional) Máximo de épocas para a etapa. Se `pace_loss` não for atingido até essa época, a etapa finaliza. O máximo é inclusivo (ex: `pace_epochs_max: 2` executa 2 épocas completas). Se omitido, o teto é `pace_epochs`.
    - `pace_loss`: (Opcional) `eval_loss` alvo (perda na validação). Depois de `pace_epochs` épocas, a etapa avança quando o `eval_loss` ao fim de uma época fica abaixo desse valor. O critério usa o `eval_loss`, e não o loss de treino, para que o avanço não dependa de sobreajuste aos dados de treino. Requer que `eval_steps` esteja configurado para que avaliações ocorram durante o treinamento. Se `pace_epochs_max` estiver configurado, o treinamento é limitado a esse teto mesmo que o loss nunca atinja o alvo. Se `pace_loss` não for definido (ou 0), a etapa sempre treina exatamente `pace_epochs` épocas.
    - `max_seq_length`: (Opcional) Define o comprimento máximo de sequência para a etapa. Se omitido (ou 0), e o `max_seq_length` global também for omitido, o valor é **estimado** a partir da coluna `token_total` do CSV de divisão (máximo + 10% de margem, arredondado para múltiplo de 128). Se definido, funciona como **teto** que trunca instâncias maiores. Convém fixá-lo quando a memória da GPU é limitada (ex: RTX 3060 12GB).
    - `learning_rate`: (Opcional) Sobrepõe o `learning_rate` global apenas nesta etapa.
    - `batch_size`: (Opcional) Sobrepõe o `batch_size` por GPU (`treinamento.batch_size.batch_size`) apenas nesta etapa. Útil quando etapas com `max_seq_length` menor permitem batch maior, ou etapas com sequências longas exigem batch reduzido para evitar OOM.
    - `warmup_steps`: (Opcional) Sobrepõe o `warmup_steps` global apenas nesta etapa. Cada etapa reconstrói o `SFTTrainer` do zero, o que **zera os momentos do Adam e reinicia o scheduler cosine** — uma rampa de aquecimento por etapa (~50-100 steps, recomendação da literatura de ReLoRA) atenua o degrau de loss na fronteira. Atenção à sentinela: o valor "não informado" é `-1`, não `0`, porque `warmup_steps: 0` é uma escolha legítima ("sem warmup nesta etapa"). O global é restaurado a cada etapa, então um override não vaza para as seguintes.
    - `unfreeze_layers_from`: (Opcional) **Descongelamento progressivo** — treina apenas os blocos transformer a partir de um corte, congelando os inferiores. Aceita dois formatos: índice absoluto (`21`) ou percentual de blocos **congelados** (`75%`, que congela os primeiros 75% e treina os 25% finais). Válido **apenas** em etapas `tipo: "full"` — em etapas LoRA a capacidade já é controlada pelo rank do adaptador, e a tentativa levanta `ValueError` na carga do YAML. Ver a seção [Descongelamento Progressivo](#-descongelamento-progressivo-progressive-unfreezing) para a política completa.

  > **Chaves desconhecidas:** as chaves de cada item de `divisao` são conferidas contra `_CHAVES_ETAPA_VALIDAS` (em `pipeline.py`). Uma chave desconhecida gera um **aviso** no log, com a lista das válidas. Sem esse aviso, um erro de digitação em `unfreeze_layers_from` desativaria o recurso sem nenhum sinal, e a etapa rodaria como full comum.

- **`treinamento`**:
  - `max_seq_length`: Comprimento máximo de sequência. Se **omitido ou 0**, é estimado a partir de `max(token_total)` dos CSVs de divisão + 10% de margem, arredondado para múltiplo de 128. Se o CSV não possuir a coluna `token_total`, a carga falha pedindo que o valor seja definido no YAML. Se **definido > 0**, funciona como teto que trunca instâncias maiores. Quando o global é estimado, cada etapa do curriculum também recebe um valor estimado a partir do seu próprio CSV, o que reduz a memória nas etapas com textos menores.
  - `filtrar_max_seq_length`: (true/false, padrão false) Se true, os exemplos de treino e validação que ultrapassam o `max_seq_length` efetivo (da etapa ou global) são **removidos** do dataset, em vez de truncados (comportamento padrão). Assim, o treino usa apenas instâncias que cabem inteiras na janela de contexto.
  - `batch_size`: um inteiro (batch por GPU, com a acumulação de gradiente em `grad_batch_size`) ou `{efetivo: N, batch_size: B}`. Na segunda forma, `grad_batch_size` é calculado como `round(N / (B × nº de GPUs))`, para que o batch efetivo fique próximo de N em máquinas com quantidades diferentes de GPUs; quando a divisão não é exata, o log informa o batch efetivo obtido.
  - `train_on_responses_only`: (true/false, padrão true) Calcula a perda apenas nos tokens da resposta (papel `assistant`), ignorando os do prompt.

## 💾 Retomada e registro dos experimentos
- **Retomada**: se um treino for interrompido, rode `--treinar` de novo. O treino continua na etapa interrompida, a partir do último checkpoint **dela** em `chkpt/` (com `treinamento.resume_from_checkpoint: true`, o padrão; ver [Escolha do checkpoint](#escolha-do-checkpoint)), e os contadores acumulados das etapas concluídas (épocas, instâncias e tokens) são restaurados.
- **Cópias do YAML**: a pasta de treinamento guarda em `treinamento_config/` uma cópia do YAML a cada execução em que ele mudou em relação à última cópia (`nome (v001).yaml`, `nome (v002).yaml`, …). O `--reset` apaga essas cópias.
- **Logs e gráficos**: a pasta de treinamento (`treinamento` ou `treinamento (<alias>)`, se `modelo.alias` estiver configurado) reúne os logs, as métricas por step (`training_metrics.jsonl`), o uso de memória, os gráficos de loss e tokens e os arquivos `modelo_info.md`, `treinamento_exemplos.md` e `treinamento_eventos.md`.

### Escolha do checkpoint

O nome `checkpoint-NNNNN` traz o step do treino inteiro. O `global_step` do `trainer_state.json`, que o HF Trainer usa para saber quantos steps já foram feitos, conta só os da etapa. Por isso um checkpoint só serve para a etapa que o gravou. Cada um tem um `etapa.json` (índice, alias e tipo da etapa, step na etapa, step global, offset e versão do lb-ds), gravado por último: a existência dele indica checkpoint completo.

A retomada examina os checkpoints do mais novo para o mais antigo e usa o primeiro que serve. O log informa o escolhido e o motivo de cada recusa.

| Situação do checkpoint | Decisão |
|---|---|
| `etapa.json` da etapa atual, com o mesmo tipo (`lora`/`full`) | retoma dele |
| `etapa.json` de outra etapa | recusa |
| Sem `etapa.json` (gravado até a 0.3.0) | retoma dele só se o step do nome for o início da etapa mais o `global_step` |
| Incompleto ou ilegível (estado, pesos ou otimizador) | recusa e tenta o anterior da mesma etapa |
| LoRA já incorporado aos pesos salvos (`lora_mesclado.json`) | recusa |
| Nenhum serve | refaz a etapa do início, a partir do modelo salvo pela anterior, com aviso no log |

- **Checkpoints recusados** que ocupam nomes que a etapa ainda vai gravar são movidos para `chkpt/recusados/`. Nada é apagado, exceto pelo `--reset`; a pasta pode ser removida para liberar espaço.
- **Modelo de partida**: `modelo_salvo.json`, na pasta do modelo, registra que etapa gravou o modelo e se a gravação terminou. Se a etapa interrompida já tinha terminado e salvo o modelo, ela é dada como concluída, sem novo treino; nesse caso, se a queda foi na última etapa, `eval_loss_mesclado` não é calculado. Se a etapa não tem checkpoint e o modelo salvo já é (ou pode ser) o dela, o treino para com erro, porque refazê-la treinaria duas vezes com os mesmos dados.
- **Melhor checkpoint**: se ele é anterior à queda e nada melhora depois, é ele que fica no modelo salvo. Se a pasta dele não existe mais, a escolha segue com os que restam da etapa, com aviso no log.
- **Falha ao carregar o checkpoint** (por exemplo, `lora.r` alterado no YAML): o treino para com erro e o modelo salvo não é alterado.
- **Métricas**: em etapas a partir da segunda, os registros de `training_metrics.jsonl` até o checkpoint retomado são mantidos, e os posteriores são refeitos.

Ao estender um treino já concluído, etapas acrescentadas no fim do YAML são treinadas em ordem, a partir do modelo salvo. Sem etapa nova, mais épocas na última etapa a fazem continuar.

- Quando a última etapa continua do checkpoint dela, os acumulados (steps, épocas, instâncias e tokens) contam cada step uma vez: 6 steps estendidos para 12 aparecem como 12.
- Quando ela roda de novo, inteira, sobre o modelo salvo (LoRA já mesclado ou sem checkpoint), os steps novos são somados aos anteriores, porque o modelo passou pelos dois treinos.
- Mais épocas em etapas já concluídas que não são a última do YAML não têm efeito, inclusive na que era a última antes de acrescentar outras.

### ⚠️ Treinos retomados com versões até a 0.3.0

Se o processo caísse numa etapa a partir da segunda antes do primeiro checkpoint dela, a retomada usava o checkpoint da etapa anterior: os steps que ela tinha eram descontados da etapa nova, que podia ser pulada inteira, sem erro. Treinos sem interrupção, de etapa única ou no modo fusão não são afetados.

Para identificar um treino afetado:

1. Em `curriculum_metrics.jsonl`, procure etapas com `etapa_inicio` repetido (houve retomada). Na etapa pulada inteira, o `etapa_fim` tem `train_loss` 0 e `global_step` maior que os steps previstos; na pulada em parte, `tempo_segundos` é menor que o esperado.
2. Isso não basta para confirmar: uma retomada correta também repete `etapa_inicio` e reduz o tempo. Compare o step do evento `CHECKPOINT ENCONTRADO`, em `treinamento_eventos.md`, com o `step_offset_acumulado` do `etapa_fim` da etapa anterior. Se o step é **menor ou igual**, o checkpoint era de outra etapa.

As etapas a partir da afetada precisam ser treinadas de novo.

---

## 📊 Relatório Estatístico e Gráficos (`--stats`)

Ao final do treinamento (ou via `--stats`), o sistema gera automaticamente um relatório completo na pasta de treinamento (ex: `<saida>/treinamento/relatorio_estatistico.md` ou `<saida>/treinamento (Grupo01-curriculum)/relatorio_estatistico.md` se `modelo.alias` estiver configurado) com gráficos e tabelas:

### Gráficos Gerados

| Gráfico | Arquivo | Conteúdo |
|---------|---------|----------|
| Evolução do Loss | `treinamento_loss.png` | Train loss, eval loss por etapa, eval loss global, transições de etapa curriculum. Escala log automática quando o range dinâmico é grande. Raleamento de labels de época quando > 10 épocas. |
| Custo Computacional | `treinamento_tokens.png` | Tokens reais acumulados × instâncias treinadas ao longo dos steps |
| Eficiência Tokens/Loss | `treinamento_eficiencia_tokens.png` | eval_loss global × eficiência marginal suavizada ao longo dos tokens acumulados |
| Uso de Memória | `hardware_memoria.png` | RAM, GPU VRAM reservada (treino e avaliação) ao longo do treinamento |

### Contagem Real de Tokens

O campo `tokens_acumulados` registrado no `training_metrics.jsonl` reflete o **número real de tokens** do dataset tokenizado, não uma estimativa baseada em `max_seq_length`. A contagem é feita uma única vez por etapa, logo após o SFTTrainer tokenizar o dataset:

```
média_tokens = sum(len(input_ids) por instância) / num_instâncias
tokens_acumulados = instâncias_processadas × média_tokens
```

Assim, a métrica de custo acompanha datasets com alta variância de comprimento (ex: instâncias de 100 a 900 tokens com `max_seq_length: 1024`). Para épocas completas, o valor é **exato**; para épocas parciais, é uma aproximação pela média de tokens por instância.

### Eficiência de Tokens (tokens/Δloss)

Métrica que quantifica o **custo computacional por unidade de melhoria**:

```
tokens_por_delta_loss = tokens_processados / (eval_loss_inicial - eval_loss_final)
```

- **Referência:** Usa `eval_loss` (validation loss), não training loss, para que a métrica não reflita sobreajuste aos dados de treino.
- **Cálculo global:** Usa **eval_loss_global** (avaliação no dataset combinado de todas as etapas). Comparável entre etapas do curriculum porque avalia sempre o mesmo dataset. É o valor apresentado no gráfico e no info text.
- **Cálculo por etapa:** Usa **eval_loss por etapa** (avaliação no dataset específico daquela etapa). Permite comparar a eficiência de cada etapa isoladamente: etapas mais fáceis tipicamente têm melhor custo-benefício. Apresentado na tabela do relatório.
- **Gráfico:** O eixo X mostra tokens acumulados (total global desde o início do treinamento). Eixo Y esquerdo mostra **eval_loss global** (azul — onde o modelo está). Eixo Y direito mostra **eficiência marginal suavizada** (vermelho — |Δloss|/Δtokens entre avaliações, suavizado com média móvel janela=3). Marcadores violeta indicam transições de etapa.
- **Interpretação:**
  - **Eficiência alta** → aprendizado rápido (cada token processado contribui significativamente)
  - **Eficiência caindo** → retornos decrescentes (modelo está convergindo)
  - **Eficiência ≈ 0** → modelo parou de melhorar (sinal natural de parada)
  - Picos de eficiência em transições de etapa indicam que o curriculum introduziu exemplos que impulsionaram o aprendizado.
- **Caso sem melhoria:** Se eval_loss não diminui (Δloss ≤ 0), a métrica é reportada como "∞ (sem melhoria)".

### Visualização Adaptativa

Todos os gráficos de treinamento se adaptam automaticamente à densidade dos dados:

- **Modo denso (> 150 pontos):** Remove marcadores de ponto individuais das séries, usa linhas mais finas (1.5px) e alpha reduzido, semelhante à visualização do TensorBoard/W&B.
- **Escala log automática (gráfico de loss):** Quando o range dinâmico do loss é grande (max/min > 5×), ativa escala logarítmica no eixo Y, o que facilita a leitura de curvas com queda rápida seguida de platô.
- **Raleamento de épocas:** Quando > 10 épocas, exibe labels apenas a cada N-ésima época (~8-10 visíveis), com as demais como linhas sutis sem texto.
- **Menor eval loss do treino:** Linha laranja nos gráficos, no menor eval_loss_global (ou eval_loss, se não houver avaliação global). Em curriculum segmentado pode não ser o modelo salvo, que é o melhor checkpoint da última etapa, registrado em `RESUMO_TREINO.md`.

---

## 🔄 Transições Curriculum: LoRA ↔ Full (Preservação de Pesos)

### Contexto

Quando o curriculum combina etapas `lora` e `full`, cada etapa parte dos pesos deixados pela anterior. `PeftModel.save_pretrained()` do PEFT grava **apenas os adaptadores LoRA**, mesmo depois de `merge_adapter()`. Por isso o merge é feito à parte, por `ModelLoader.salvar_lora_mesclado()`.

### Regras

1. **Full sempre em 16 bits**: etapas `full` forçam `nbits=16` (pesos int4/int8 não suportam gradientes).
2. **Merge no fim de cada sequência LoRA**: em pipelines mistos, quando a próxima etapa é `full` ou o treino terminou, o LoRA é somado aos pesos base e a saída fica com o modelo completo, sem adaptadores.
3. **Merge em 16 bits**: o delta de cada camada é somado aos pesos base lidos do disco em 16 bits, também quando a etapa LoRA rodou em 4 bits. O modelo em memória não é alterado e não há requantização. O resultado é gravado na precisão do modelo base (bf16), e cada peso é arredondado: a parte do delta menor que meio passo dessa precisão não fica nos pesos. Medido com o adaptador de um treino LoRA do Qwen2.5-7B (r=16, 4 épocas, LR 2e-5): o delta gravado tem cosseno 0,987 com o exato e erro relativo de 16%, e 31% dos pesos das camadas com LoRA não mudam. Um LoRA com menos treino tem deltas menores e perde proporcionalmente mais.
4. **Conferência antes de gravar**: os arquivos da saída só são trocados se o LoRA foi aplicado em todas as camadas treinadas. Se não, o treino para com erro e a saída fica como estava. O merge precisa de espaço em disco para mais uma cópia do modelo. Se o processo for interrompido durante a troca dos arquivos, `lora_mesclado.json` fica com `"concluido": false` e a execução seguinte para com erro, porque os pesos e o adaptador da saída podem não corresponder.
5. **Entre etapas LoRA seguidas**: o mesmo adaptador continua treinando. A saída fica com o adaptador e, se houve etapa `full` antes, com os pesos completos dela, que são a base do adaptador.
6. **Retomada**: `lora_mesclado.json` registra até que checkpoint o LoRA já está nos pesos salvos. Esses checkpoints não são retomados, porque o adaptador seria aplicado em dobro. Ao aumentar as épocas de um pipeline misto já concluído que termina em LoRA, a última etapa roda de novo, inteira, com um LoRA novo sobre o modelo salvo.

### Exemplo: LoRA 4 bits → Full 16 bits → LoRA 4 bits

| Fim da etapa | Ação | Pasta de saída |
|---|---|---|
| 1. `lora` | Soma o LoRA ao modelo base original | Modelo completo (base + LoRA 1) |
| 2. `full` | Salva o modelo completo | Modelo completo (etapa 2) |
| 3. `lora` | Soma o LoRA ao modelo da etapa 2 | Modelo completo (etapa 2 + LoRA 3) |

### Transições em memória

| Transição | Recarga? | Ação |
|---|---|---|
| lora→lora | Não | Mantém o modelo e o adaptador, que continua treinando |
| full→full | Não (se a atenção for a mesma) | Mantém o modelo e reconfigura `requires_grad` |
| lora→full | Sim, sempre | Recarrega em 16 bits o modelo já mesclado, sem adaptadores |
| full→lora | Sim, se `nbits` ou a atenção mudam | Recarrega o modelo salvo pela etapa full e aplica um LoRA novo |

**LoRA novo:** a primeira etapa LoRA depois de uma `full` começa com adaptadores do zero, sobre os pesos já consolidados. Na retomada no meio da etapa, os adaptadores vêm do checkpoint dela (`chkpt/`).

**Fronteiras com `nbits: 4`:** as etapas LoRA treinam e avaliam sobre a base quantizada em 4 bits; o merge e as etapas `full` usam os pesos em 16 bits. O LoRA é somado a pesos ligeiramente diferentes daqueles sobre os quais treinou, e o eval das etapas LoRA não mede o modelo mesclado. Com `nbits: 16` nas etapas LoRA essa diferença não existe.

- Em LoRA→Full, o primeiro eval da etapa `full` mede o modelo mesclado e deve ficar perto do último eval da etapa LoRA. Um valor no patamar do modelo base indica que o LoRA não se transferiu para a base em 16 bits.
- Em pipelines que terminam em LoRA, o modelo mesclado é recarregado em 16 bits e avaliado depois da última etapa, na validação global (ou na da etapa, se não houver global). O valor fica em `metrics_summary.json` (`eval_loss_mesclado`), em `RESUMO_TREINO.md` e no log, ao lado do eval do modelo em memória. Não entra em `training_metrics.jsonl`: as curvas e o custo continuam sendo os do treino. Custa uma carga do modelo e um eval a mais; se falhar (por exemplo, por falta de memória), o treino termina com um aviso.

### ⚠️ Versões até a 0.2.1

O LoRA **não era incorporado** ao modelo salvo em pipelines mistos, apesar da mensagem `MERGE+SAVE` no log:

- **LoRA → Full:** a etapa `full` partia do modelo anterior ao LoRA (o modelo base, se não houve `full` antes).
- **Full → LoRA:** o modelo salvo era o da última etapa `full`, sem as etapas LoRA seguintes.

Pipelines só com LoRA ou só com Full não são afetados. Em Full → LoRA, o modelo correto pode ser recuperado sem novo treino se houver o checkpoint do adaptador: basta somá-lo ao modelo salvo. Em LoRA → Full, as etapas a partir da primeira `full` precisam ser treinadas de novo.

### Arquivos Chave

- `model_loader.py` → `ModelLoader.salvar_lora_mesclado()` (merge em 16 bits e conferência).
- `trainer.py` → `_save_model()` (quando mesclar), `_load_model()` (de onde partem os pesos), `_aplicar_etapa_curriculum()` (recarga entre etapas), `_avaliar_modelo_mesclado()` (eval do modelo salvo).
- `retomada.py` → `escolher_checkpoint()` (que checkpoint retomar) e `ler_modelo()` (de que etapa é o modelo salvo).
- `actions.py` → `_detectar_tipo_modelo_saida()` (identifica se a saída é Lora puro ou Full auto-contido).

---

## 🧊 Descongelamento Progressivo (Progressive Unfreezing)

### Contexto e motivação

O parâmetro por etapa `unfreeze_layers_from` permite que a **capacidade do modelo cresça ao longo do curriculum** sem trocar de técnica. É uma alternativa ao escalonamento LoRA→Full que evita três variáveis confundidoras de uma vez: **sem merge de adaptadores, sem mudança de quantização, sem troca de espaço de busca**.

A propriedade central é que as transições são ***function-preserving***: na fronteira entre etapas, **nenhum peso muda** — apenas mais blocos passam a ter `requires_grad = True`. O modelo que termina a etapa N é bit-a-bit o mesmo que começa a etapa N+1. Isso não acontece nas transições LoRA→FF, onde o merge altera os pesos.

Os blocos inferiores congelados funcionam como **âncora do conhecimento pré-treinado**, cumprindo papel análogo à regularização implícita do LoRA, mas sem restringir o espaço de busca a atualizações de baixo rank.

### Por que a implementação é pequena

O loop de `train()` reconstrói o `SFTTrainer` do zero a cada etapa, e o `Trainer` do HF monta o otimizador **filtrando `p.requires_grad`**. Basta portanto ajustar os flags antes de `_build_trainer` — exatamente o que `_aplicar_etapa_curriculum()` já fazia para alternar `full`/`lora`. O unfreeze é um refinamento do ramo `full`.

Entre etapas `full` consecutivas com o mesmo `nbits` (16), `precisa_recarregar` é `False`: o modelo **permanece em memória** e a transição é puramente uma reconfiguração de flags.

### Os dois formatos

| Formato | Exemplo | Significado |
|---|---|---|
| Índice absoluto | `unfreeze_layers_from: 21` | Treina os blocos com índice ≥ 21 |
| Percentual | `unfreeze_layers_from: 75%` | Congela os primeiros 75% dos blocos, treina os 25% finais |

**Decisão de design:** o percentual **não** é convertido no parse do YAML — o número de blocos só é conhecido após o carregamento do modelo. A etapa carrega a especificação bruta em `unfreeze_layers_pct` e a resolução para índice absoluto acontece em `_aplicar_unfreeze_parcial()`, contra `model.config.num_hidden_layers`.

O ganho é **portabilidade**: `75%` significa a mesma fração de profundidade em qualquer modelo. No Qwen 2.5, tanto o 1.5B quanto o 7B têm 28 blocos, então `75/50/25/0%` resolvem para `21/14/7/0` nos dois — o mesmo YAML descreve o protocolo em ambas as escalas.

> Nota YAML: `unfreeze_layers_from: 75%` sem aspas já é lido como a string `"75%"` pelo `yaml.safe_load` (o `%` impede a interpretação numérica). Aspas são opcionais.

### Política de congelamento

| Grupo de parâmetros | Regra |
|---|---|
| Bloco `layers.N.*` | Treinável se `N >= from_layer` |
| `embed_tokens` e `lm_head` | Treináveis **apenas** se `from_layer == 0` |
| Demais float (norm final, etc.) | Sempre treináveis |
| Parâmetros quantizados (int4/int8) | Intocados — não suportam gradiente |

#### Decisão: `lm_head` congelado junto com os embeddings

**Problema:** no Qwen 2.5 **1.5B**, `lm_head.weight` compartilha o tensor de `embed_tokens.weight` (`tie_word_embeddings: true`) — o par é **um parâmetro só**. No **7B** eles são tensores **separados** (untied, ~545M cada).

Se `lm_head` caísse na regra "demais float → sempre treinável", o mesmo protocolo treinaria a cabeça desde a primeira etapa no 7B e não no 1.5B. Os 545M da cabeça do 7B inflariam a etapa de 75% congelado para ~28% dos parâmetros, contra ~21% no 1.5B, **quebrando a comparabilidade entre experimentos**.

**Decisão:** congelar `lm_head` junto com `embed_tokens` até `from_layer == 0`. A progressão de capacidade fica praticamente idêntica nos dois modelos (medido nas arquiteturas reais):

| Corte | Qwen 2.5 1.5B (tied) | Qwen 2.5 7B (untied) |
|---|---|---|
| `75%` | 327.586.304 / 1.543.714.304 = **21,2%** | 1.631.408.128 / 7.615.616.512 = **21,4%** |
| `50%` | 655.171.072 = **42,4%** | 3.262.812.672 = **42,8%** |
| `25%` | 982.755.840 = **63,7%** | 4.894.217.216 = **64,3%** |
| `0%` | 1.543.714.304 = **100%** | 7.615.616.512 = **100%** |

A diferença residual (21,2% vs 21,4%) vem apenas da proporção entre blocos e embeddings ser ligeiramente diferente nas duas escalas — não de assimetria na política.

O gradiente continua fluindo **através** da cabeça congelada para os blocos superiores — isso é esperado e não impede o treinamento. Para a dissertação, a decisão se documenta como escolha de desenho: embeddings e cabeça como âncora do conhecimento pré-treinado.

#### Gradient checkpointing com camadas iniciais congeladas

Com as primeiras camadas congeladas, a entrada do primeiro bloco *checkpointed* não exige gradiente e o backward é cortado. A solução é `model.enable_input_require_grads()` — o mesmo mecanismo que o PEFT usa ao treinar adaptadores sobre base congelada.

**Guarda de idempotência:** a implementação do HF registra um forward hook nos embeddings e sobrescreve `_require_grads_hook` **sem remover o anterior**. Como o método roda uma vez por etapa (4× nos protocolos de unfreeze) sobre um modelo que permanece em memória, sem a guarda os hooks se acumulariam. O código só chama o método se ainda não houver hook registrado.

### Restrições e validações

1. **Só com `tipo: "full"`** — em etapas LoRA a capacidade já é controlada pelo rank; a tentativa levanta `ValueError` na carga do YAML (falha antes de alocar GPU).
2. **Incompatível com LoRA aplicado em memória** — `_aplicar_unfreeze_parcial()` levanta `ValueError` se `_lora_applied` for `True`. Protocolos de unfreeze devem ser pipelines 100% `full`.
3. **Percentual fora de 0–100%** ou valor não-numérico → `ValueError` com mensagem orientativa no parse.
4. **`from_layer >= num_hidden_layers`** (ex.: `100%`) → warning explícito; nenhum bloco treinável, apenas a norm final.
5. **`"75"` sem `%`** → interpretado como bloco absoluto 75, caindo no warning do item 4. Comportamento definido, não silencioso.

### Leitura dos logs

O resumo do curriculum mostra o corte **como declarado no YAML** (o percentual ainda não foi resolvido nesse ponto):

```
📋 Curriculum: 4 etapa(s) configurada(s)
   [0] alias='fácil-uf75pct', tipo=full, epochs=2, unfreeze_from=75%, arquivo=divisao_....csv
   [1] alias='médio-uf50pct', tipo=full, epochs=2, unfreeze_from=50%, arquivo=divisao_....csv
```

**Decisão de nomenclatura:** o rótulo é `unfreeze_from=`, não `unfreeze=`. Sem o `from`, "unfreeze=75%" se lê naturalmente como "75% descongelado" — o **inverso** do significado real (75% congelado, 25% final treinável). O `from` transforma o número numa *posição* na profundidade do modelo, e de quebra espelha o nome da chave YAML. O formato absoluto usa o mesmo prefixo: `unfreeze_from>=21`.

No início de cada etapa, o log resolve o corte e mostra o efeito concreto:

```
🧊 Unfreeze 75% congelado (7 camadas finais treináveis ≈ 25%): blocos 21-27 de 28 (etapa 'fácil-uf75pct')
ℹ️  Âncora de conhecimento pré-treinado: tensor único tied embed_tokens/lm_head permanece(m) CONGELADO(S) até unfreeze_layers_from: 0.
🧊 Unfreeze parcial (etapa 'fácil-uf75pct'): blocos >= 21 treináveis (327.586.304 params) | blocos congelados: 982.752.768 | embeddings+cabeça congelados: 233.373.696 | norm (sempre treinável): 1.536
🔓 Modo FULL: 327.586.304/1.543.714.304 parâmetros desbloqueados para treinamento
```

O contador `Modo FULL: X/Y` deve **crescer etapa a etapa**. Quando o percentual não divide exato (ex.: 30% de 28 = 8,4 → bloco 8), o log registra o índice efetivo, deixando o arredondamento documentado nos artefatos.

### Validação recomendada antes de submeter uma fila longa

Rodar `--datasets` (dry-run) confirma o parse e a listagem das etapas sem alocar GPU. No início da etapa 1, verificar nos primeiros ~50 steps que o loss desce e que não há warning de gradiente nulo — barato e conclusivo.

### Exemplo: currículo alinhado à capacidade

```yaml
curriculum:
  divisao:
  - dataset_filtro: {"dificuldade": "facil"}
    alias: "fácil-uf75pct"
    tipo: "full"
    unfreeze_layers_from: 75%  # 75% congelado = bloco 21 (28 blocos): treina 21-27 (25% finais)
    pace_epochs: 2
    learning_rate: 5e-06
  - dataset_filtro: {"dificuldade": "medio"}
    alias: "médio-uf50pct"
    tipo: "full"
    unfreeze_layers_from: 50%  # 50% congelado = bloco 14 (28 blocos): treina 14-27 (50% finais)
    pace_epochs: 2
    learning_rate: 5e-06
  - alias: "completo-uf0pct"
    tipo: "full"
    unfreeze_layers_from: 0%   # 0% congelado = tudo treinável, inclui embeddings/lm_head
    pace_epochs: 2
    learning_rate: 3e-06       # LR menor na capacidade plena (params recém-liberados
                               # entram com momentos Adam zerados)

treinamento:
  nbits: 16                    # Full FT: sempre 16 bits em todas as etapas
  max_grad_norm: 0.3           # Aperta o clip: estabiliza os primeiros steps após cada
                               # descongelamento (momentos zerados + sequências longas)
  warmup_steps: 100            # Rampa após cada reset de otimizador
```

Dados e capacidade progridem **juntos**: pouca capacidade para conteúdo simples, capacidade plena para o conjunto completo. O comentário ao lado de cada percentual registra o índice absoluto resolvido, para leitura direta sem precisar consultar a arquitetura.

### Arquivos Chave

- `pipeline.py` → `EtapaCurriculum` (campos `unfreeze_layers_from` / `unfreeze_layers_pct` / `warmup_steps`), `construir_etapas()` (parse dual, whitelist de chaves, validação de tipo), `_CHAVES_ETAPA_VALIDAS`.
- `trainer.py` → `_aplicar_unfreeze_parcial()` (resolução do percentual + política de congelamento), `_aplicar_etapa_curriculum()` (integração no ramo `full`, override de `warmup_steps`), `train()` (`global_defaults` com anti-vazamento de overrides entre etapas).

---

## 🔥 Decisões de Implementação: Liger Kernel e Flash Attention 2

### Contexto

Sobre o stack HuggingFace Transformers + PEFT + TRL, duas otimizações de memória estão integradas como opções configuráveis no YAML:

```yaml
treinamento:
  flash_attention_2: true   # Atenção O(n) em VRAM em vez de O(n²)
  liger_kernel: true         # Fused cross-entropy, RoPE, RMSNorm (~40% menos pico de VRAM)
```

Ambas são `true` por padrão e conferidas no início do treino, antes do carregamento do modelo (ver *Decisão 3: Defaults e Validação*).

---

### Flash Attention 2

**O que faz:** Implementação de atenção com complexidade de memória O(n) em vez de O(n²), o que pesa em sequências longas (ex: `max_seq_length: 35840`).

**Detecção:** Usa `transformers.utils.is_flash_attn_2_available()` no nível do módulo (`model_loader.py`). A detecção via `import flash_attn` diretamente não é confiável — a função do Transformers verifica a mesma coisa que é checada internamente quando se passa `attn_implementation="flash_attention_2"`.

**Fallback:** Se o modelo não suportar Flash Attention 2 (ex: arquitetura incompatível) ou o pacote não estiver instalado, o fallback padrão é para `attn_implementation="eager"` (atenção padrão do PyTorch). **Nota:** O kernel SDPA do PyTorch causa overflow e NaN loss no step 0 quando combinado com LoRA em bfloat16 em GPUs Hopper (H100). Por isso o fallback é `"eager"`.

Em **Full FT** sem o pacote `flash-attn`, `full_com_sdpa: true` na chave `treinamento` do YAML troca o fallback por SDPA, que usa menos VRAM que o `eager`, partindo da premissa de que o NaN observado com LoRA não ocorre em Full FT. A escolha é feita por etapa: etapas `full` usam SDPA, etapas `lora` continuam com `eager`, e o modelo é recarregado quando o tipo muda de uma etapa para a seguinte.

**Arquivo:** `model_loader.py` → `ModelLoader.load_base_model()`.

---

### Liger Kernel (AutoLigerKernelForCausalLM)

**O que faz:** Substitui `AutoModelForCausalLM` por `AutoLigerKernelForCausalLM`, que aplica **fused kernels** para cross-entropy loss, RoPE e RMSNorm. A principal economia vem da fused cross-entropy: em vez de materializar o tensor completo de logits `(batch × seq_len × vocab_size)`, a loss é computada diretamente a partir dos hidden_states, reduzindo o pico de VRAM em ~40%.

**Consequência arquitetural:** `outputs.logits` retorna `None` quando o Liger Kernel está ativo (os logits nunca são materializados).

**Arquivo:** `model_loader.py` → `ModelLoader.load_base_model()` (carregamento), `trainer.py` (validação e patches).

#### Decisão 1: Múltiplas GPUs — fused cross-entropy desligada

**Problema:** A fused cross-entropy loss do Liger Kernel exige que `hidden_states` e `lm_head.weight` estejam no **mesmo device**. Com `device_map="auto"` e múltiplas GPUs, o Accelerate distribui camadas entre GPUs (model parallelism), causando `RuntimeError: Expected all tensors to be on the same device`.

**Decisão:** com `device_map="auto"` e mais de uma GPU visível, o loader desliga a fused cross-entropy do Liger (`cross_entropy` e `fused_linear_cross_entropy`) e registra um aviso no log. A perda passa a ser calculada pelo Transformers, os demais kernels do Liger (RoPE, RMSNorm) continuam ativos e o treino segue com as camadas distribuídas entre as GPUs (`ModelLoader.load_base_model()`, [model_loader.py](../src/lbds/treinamento/model_loader.py)).

**Consequência:** sem a fused CE, os logits são materializados e o pico de VRAM cresce (ver [Custo de VRAM quando a fused CE está desativada](#custo-de-vram-quando-a-fused-cross-entropy-está-desativada)). Para treinar numa única GPU com a fused CE ativa, restrinja as GPUs visíveis: `export CUDA_VISIBLE_DEVICES=0`.

#### Decisão 2: Informar o TRL via `use_liger_kernel` no SFTConfig

**Problema:** O TRL SFTTrainer (`compute_loss`) possui dois blocos que acessam `outputs.logits`:
1. **Entropia**: `entropy_from_logits(outputs.logits)`
2. **Token accuracy**: `outputs.logits[..., :-1, :].contiguous()`

Ambos estão protegidos por `if not self.args.use_liger_kernel`, mas esse parâmetro precisa ser passado ao `SFTConfig`.

**Decisão inicial (revertida):** passar `use_liger_kernel=treino_cfg.liger_kernel and _LIGER_DISPONIVEL` ao `SFTConfig`, para que o TRL pulasse nativamente os dois blocos.

**Problema descoberto — double patching:** `use_liger_kernel=True` no `SFTConfig` faz o **TRL re-aplicar** os patches do Liger por conta própria, incluindo a **fused cross-entropy**. Quando o model loader já carregou o modelo com `AutoLigerKernelForCausalLM` tendo *propositalmente desativado* a fused CE (o que ele faz sempre que `attn_implementation != "flash_attention_2"`, para evitar NaN com SDPA), o TRL a reabilita por cima — e o loss vira NaN imediatamente.

**Decisão atual:** `use_liger_kernel=False` fixo no `SFTConfig` (montado em `LLMsTrainer._build_trainer()`, [trainer.py](../src/lbds/treinamento/trainer.py)). O Liger é aplicado **num único lugar** — o model loader, via `AutoLigerKernelForCausalLM` — e o TRL não participa dessa decisão.

**Consequência a conhecer:** com `use_liger_kernel=False`, os blocos de entropia e token accuracy do TRL **sempre executam**. Se a fused CE estiver ativa, `outputs.logits` é `None` e o monkey-patch abaixo cobre o caso. Se a fused CE estiver **desativada** (sem `flash-attn` real), os logits são materializados e esses blocos passam a operar sobre um tensor grande — ver [Custo de VRAM quando a fused CE está desativada](#custo-de-vram-quando-a-fused-cross-entropy-está-desativada).

**Rede de segurança:** Um monkey-patch de `entropy_from_logits` é aplicado uma única vez, logo antes de instanciar o `SFTTrainer` (`_aplicar_patch_trl_liger()` em [trainer.py](../src/lbds/treinamento/trainer.py)), retornando `torch.tensor(0.0)` quando `logits is None`. Este patch é seguro mesmo sem Liger — é um passthrough transparente (único `is None` check, overhead de nanossegundos). Com `use_liger_kernel=False` no `SFTConfig`, ele deixou de ser apenas uma proteção defensiva e passou a ser o mecanismo **efetivo** que evita o crash quando a fused CE está ativa.

---

### Custo de VRAM quando a fused cross-entropy está desativada

O loader desativa `cross_entropy` e `fused_linear_cross_entropy` do Liger sempre que `attn_implementation != "flash_attention_2"` (`ModelLoader.load_base_model()`, [model_loader.py](../src/lbds/treinamento/model_loader.py)) — ou seja, **em qualquer máquina sem o pacote `flash-attn` instalado**, mesmo com `flash_attention_2: true` no YAML (o YAML expressa intenção; o fallback é `eager`/SDPA). O aviso aparece no log:

```
⚠️  Liger Kernel: desativando cross_entropy pois flash_attention_2 está desativado (evita NaN no eval loss com SDPA)
```

Sem a fused CE, `outputs.logits` é materializado inteiro, e o tensor escala com o **vocabulário**:

```
logits = batch × seq_len × vocab_size
```

No Qwen 2.5 (`vocab_size: 151936`), em bf16 **e** no upcast fp32 que a cross-entropy e a entropia fazem:

| batch × seq | logits bf16 | + upcast fp32 | pico da cadeia |
|---|---|---|---|
| 1 × 1024 | 0,29 GiB | 0,58 GiB | **0,87 GiB** |
| 1 × 2048 | 0,58 GiB | 1,16 GiB | **1,74 GiB** |
| 2 × 8192 | 4,64 GiB | 9,27 GiB | **13,91 GiB** |

Para comparação, o custo **estático** de um Full FT do Qwen 1.5B (pesos bf16 2,88 + grads 2,88 + `adamw_8bit` 2,88) é 8,63 GiB. A última linha da tabela sozinha já estoura qualquer GPU de consumo.

**Sintoma sob WSL2 — não é um OOM limpo:** quando a VRAM se esgota, o driver WDDM pagina para a RAM do host via PCIe em vez de falhar. O treino fica ordens de magnitude mais lento (ex.: 37 s/it) e eventualmente aborta com:

```
torch.AcceleratorError: CUDA error: unknown error
  ...
  File ".../trl/trainer/sft_trainer.py", line 1297, in compute_loss
    entropy = self.accelerator.gather_for_metrics(entropy).mean().item()
```

O `.item()` é apenas o ponto de **sincronização** onde o erro assíncrono aflora — não a linha culpada. Diagnóstico por eliminação:

| Sintoma | Causa provável |
|---|---|
| `CUDA error: device-side assert triggered` + `indexSelectLargeIndex` | Índice fora do vocabulário (OOV real) |
| `torch.OutOfMemoryError: CUDA out of memory` | Falta de VRAM, reportada limpa (típico em Linux nativo) |
| `CUDA error: unknown error` + s/it muito alto | Exaustão de VRAM sob WSL2/WDDM (paginação PCIe) |

**Mitigações, em ordem de eficácia:**
1. Reduzir `max_seq_length` — ataca a causa, pois o tensor é linear em `seq_len`.
2. Reduzir `batch_size` por GPU e compensar com `grad_batch_size` (mantém o batch efetivo).
3. Instalar `flash-attn`, que reativa a fused CE e elimina a materialização dos logits.

O YAML `04_treinar_d_mini_uf.yaml` do pubmed-experimento ([llms](https://github.com/luizanisio/llms)) documenta esse orçamento no cabeçalho e serve de molde para rodadas locais em GPUs de 12 GB.

#### Decisão 3: Defaults e Validação

**Defaults no YAML:** `flash_attention_2` e `liger_kernel` são `true` por padrão, para que as duas otimizações fiquem ativas sempre que o ambiente as suporte.

**Validação no início do treino:** antes de carregar o modelo, o treino confere as duas opções e para com `RuntimeError`, com as instruções de instalação ou de como desativar a opção no YAML, quando:
- `liger_kernel: true` e o pacote `liger-kernel` não está instalado;
- `flash_attention_2: true` e não há nem o pacote `flash-attn` nem o backend flash do SDPA no PyTorch.

Com `flash_attention_2: true`, sem o pacote `flash-attn` mas com o SDPA do PyTorch disponível, o treino segue com o fallback descrito em *Flash Attention 2* (`eager`, ou `sdpa` nas etapas `full` com `full_com_sdpa: true`).

---

### Resumo das Dependências Opcionais

| Otimização | Pacote | Instalação | Flag YAML | Detecção |
|---|---|---|---|---|
| Flash Attention 2 | `flash-attn` | `pip install flash-attn --no-build-isolation` | `flash_attention_2: true` | `is_flash_attn_2_available()` |
| Liger Kernel | `liger-kernel` | `pip install liger-kernel` | `liger_kernel: true` | `import AutoLigerKernelForCausalLM` |

---

## 🏗️ Organização do código

| Módulo | Papel |
|---|---|
| `cli.py`, `actions.py` | CLI `lbds-treinar` e as ações que ela executa (treinar, reset, dicas) |
| `avaliar.py`, `export.py` | CLI `lbds-predizer`: `--info`, `--stats`, predições e merge. Roda em processo separado do treino, de modo que predições e estatísticas não disputam VRAM com o grafo de autograd e os estados do otimizador |
| `config.py` | `YamlTreinamento`: carga e validação do YAML |
| `pipeline.py` | `EtapaCurriculum`, `construir_etapas()` e `CurriculumTracker` (`curriculum_state.json` e `curriculum_metrics.jsonl`) |
| `retomada.py` | escolha do checkpoint na retomada, melhor checkpoint e registro do modelo salvo (`etapa.json` e `modelo_salvo.json`) |
| `dataset.py` | carga das entradas e saídas, divisão treino/validação/teste e descriptografia |
| `trainer.py` | `LLMsTrainer`: carga do modelo, etapas do curriculum, descongelamento e salvamento |
| `fusao.py` | modo fusão (ver [`treinamento_unfreeze_fusao.md`](treinamento_unfreeze_fusao.md)) |
| `model_loader.py` | `ModelLoader`: modelo base, quantização, LoRA, Liger Kernel e implementação de atenção |
| `predicoes.py` | `UtilPredicao` (classe base abstrata) e os motores `UtilPredicaoHF`, `UtilPredicaoVLLM` e `UtilPredicaoOllama` |
| `to_ollama.py` | `Modelfile` gerado no merge (ver [`treinamento_ollama.md`](treinamento_ollama.md)) |
| `graficos.py`, `report.py`, `historico.py` | gráficos, relatório estatístico e arquivos de histórico da pasta de treinamento |

## 🚧 Limitações conhecidas

### 1. Chat template na predição com vLLM
Modelos *Instruct* (ex: Qwen2.5-7B-Instruct) que recebem o prompt sem o chat template tendem a encerrar a geração de imediato (EOS, `output_tokens=1`). Por isso o motor vLLM do `lbds-predizer` formata as mensagens com `apply_chat_template(..., add_generation_prompt=True)` antes de gerar. Em inferências feitas fora do pacote, aplique o mesmo template.

### 2. `max_position_embeddings` no vLLM
O vLLM recusa um `max_model_len` maior que o `max_position_embeddings` do `config.json` do modelo (32.768 nos Qwen2.5-Instruct), mesmo quando o modelo aceita contextos maiores com RoPE scaling. O motor vLLM do lb-ds define `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` (sem sobrescrever um valor já presente no ambiente) para aceitar esses contextos.

## 🔭 Trabalhos futuros

- **Treino distribuído (DDP, DeepSpeed/ZeRO, FSDP)**: hoje o treino roda num único processo com `device_map="auto"` (camadas distribuídas entre as GPUs, ou seja, paralelismo de modelo), e nesse modo a fused cross-entropy do Liger é desligada (ver a seção do Liger Kernel). Expor DDP, DeepSpeed (ZeRO) ou FSDP no YAML exigiria um ponto de entrada compatível com `accelerate launch`/`torchrun`.
- **Modelos multimodais** (ex: Qwen-VL, Llama 3.2 Vision): o dataset e os motores de predição trabalham com pares de texto (prompt e resposta). Entradas com imagem exigiriam estender a carga do dataset e os motores de `predicoes.py`.
