# Documentação do lb-ds

Índice dos documentos desta pasta. Para instalação e visão geral do pacote, veja o
[README principal](../README.md).

| Documento | Conteúdo |
|---|---|
| [`formatos_e_yaml.md`](formatos_e_yaml.md) | Contrato de dados de cada ferramenta (`lbds-extrair`, `lbds-comparar`, `lbds-avaliar`): chaves do YAML, colunas de entrada e arquivos de saída, regras de caminhos e `.env` |
| [`comparar_extracoes.md`](comparar_extracoes.md) | Como usar o `lbds-comparar`: configuração do YAML, métricas por campo, campos virtuais, entrada via parquet, estatística frequentista e bayesiana, recortes de protocolos e divisões de treino por dificuldade |
| [`realizar_avaliacoes.md`](realizar_avaliacoes.md) | Como usar o `lbds-avaliar`: grupos de avaliadores (juiz LLM ou humanos), gate de validação do juiz em três critérios, calibração da ROPE e relatórios gerados |
| [`util_est_bayesiana_heatmap.md`](util_est_bayesiana_heatmap.md) | Guia de leitura do heatmap bayesiano e do gráfico de diferenças: cores, classificação das células, armadilhas e como gerar as figuras pela API |
| [`regras_campos_vazios.md`](regras_campos_vazios.md) | Como campos vazios ou ausentes são pontuados nas métricas (ambos vazios = 1,0; só um vazio = 0,0) |
| [`util_bertscore.md`](util_bertscore.md) | BERTScore: janela deslizante para textos longos, cache em disco e variáveis de ambiente |
| [`treinamento.md`](treinamento.md) | Como usar o `lbds-treinar` e o `lbds-predizer`: instalação do extra `[treino]`, YAML de treino, curriculum, LoRA/QLoRA e Full FT, checkpoints, otimizações de VRAM e predição |
| [`treinamento_unfreeze_fusao.md`](treinamento_unfreeze_fusao.md) | Descongelamento progressivo (unfreeze) e modo fusão: etapas num único `trainer.train()`, gating de LR por camada e escolha do melhor checkpoint global |
| [`treinamento_ollama.md`](treinamento_ollama.md) | Exportação do modelo treinado para o Ollama: merge LoRA + base, GGUF e `Modelfile` |

## 📊 Estatísticas do `lbds-comparar`

Cada combinação de campo e métrica listada em `estatistica.metricas_automaticas` (`campos` ×
`metricas`) gera uma análise com os testes abaixo, opcionalmente por recorte de protocolos. Sem
essas listas, a frequentista usa o campo `(global)` de cada métrica configurada.
O detalhamento está em [`comparar_extracoes.md`](comparar_extracoes.md).

| Abordagem | Teste / saída | Pergunta respondida |
|---|---|---|
| Descritiva | Média, σ, mediana, quartis, rank médio, % de escores perfeitos | Como cada protocolo se distribui? |
| Frequentista | Friedman (χ², W de Kendall) | Há diferença entre os protocolos em geral? |
| Frequentista | Shapiro-Wilk das diferenças pareadas | As diferenças são aproximadamente normais? |
| Frequentista | Wilcoxon par a par + correção de Holm, com *r* e *d* de Cohen | Quais pares diferem, e com que tamanho de efeito? |
| Frequentista | Nemenyi / diagrama de distância crítica (CD) | Quais protocolos formam grupos sem diferença significativa? |
| Bayesiana | `baycomp.CorrelatedTTest` com ROPE (heatmap e matriz par a par) | Qual a probabilidade de cada par ser superior, equivalente ou inferior? |
| Bayesiana | Gráfico de diferenças (diferença média com IC 95%) | Quanto separa cada par, em relação à ROPE? |
| Bayesiana | Sensibilidade à ROPE (ROPE/2, ROPE, 2·ROPE) e ROPE mínima por par | A conclusão depende da margem escolhida? |
| Bayesiana | Síntese de relações e verificação de ciclos | Quantas vezes cada protocolo vence, empata ou fica incerto? |

As análises bayesianas aceitam dois alvos: as notas Likert do juiz LLM (métrica principal) e
as métricas automáticas (ROUGE, BERTScore, SBERT…), que medem fidelidade ao modelo base e
servem como triangulação.

## 🖼️ Exemplos de figuras

As duas figuras vêm do exemplo [`exemplos/summa/02_comparar_b_d1.yaml`](../exemplos/summa/02_comparar_b_d1.yaml)
(20 acórdãos; protocolo `B` contra três réplicas de `D1`; ROUGE-L no campo virtual `Likert`;
ROPE = 0,0153).

### Heatmap bayesiano

![Heatmap bayesiano pareado — exemplo Summa](imagens/summa_bayes_b_vs_d1_likert_heatmap.png)

Cada célula mostra a relação da linha com a coluna: verde = superior, azul = equivalente,
vermelho = inferior, cinza = incerto (nenhuma probabilidade atingiu 0,95). O número é a
probabilidade posterior da categoria dominante. Aqui, `B` supera `D1` e `D1a`, e os demais
pares ficam incertos com 20 documentos.

### Gráfico de diferenças

![Gráfico de diferenças entre pares — exemplo Summa](imagens/summa_bayes_b_vs_d1_likert_diferencas.png)

Mostra a magnitude por trás do heatmap: o ponto é a diferença média de cada par, a barra é o
IC 95% e a faixa azul é a ROPE. A cor repete a classificação do heatmap, e à direita aparece
a probabilidade de equivalência do par. Em `B − D1` a diferença fica bem à direita da ROPE.
Nos pares entre réplicas de `D1`, os intervalos cruzam a faixa e o zero, por isso a evidência
não basta para afirmar superioridade nem equivalência.

Guia completo de leitura: [`util_est_bayesiana_heatmap.md`](util_est_bayesiana_heatmap.md).
