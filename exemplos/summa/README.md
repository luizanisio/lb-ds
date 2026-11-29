# Exemplo Summa — calibração da ROPE por réplicas e comparação entre protocolos

Recorte de **20 acórdãos do STJ** do experimento Summa (projeto
[`llms`](https://github.com/luizanisio/llms)). Cada documento tem a extração estruturada
(JSON com tipo, matéria, dispositivo, data, temas com argumentos, normas, jurisprudência,
doutrina e conceitos, e resumo) feita por cinco fontes:

| Arquivo | Fonte |
|---|---|
| `dados/gabarito_qwen235b.parquet` | Qwen3-235B, o "professor": referência da comparação |
| `saidas/saida_qwen7b_b.parquet` | Qwen2.5-7B ajustado no protocolo **b** |
| `saidas/saida_qwen7b_d1.parquet`, `_d1a`, `_d1b` | o protocolo **d1** treinado três vezes (réplicas) |

> **Tratamento dos dados.** O campo `Partes` foi removido de todas as extrações. Os nomes de
> partes privadas que apareciam em outros campos (sobretudo no `Resumo`) foram substituídos
> por `[PESSOA_n]` e `[EMPRESA_n]`, com o mesmo placeholder nas cinco fontes de cada documento,
> de modo que a comparação continua válida. O número do próprio processo, quando citado no
> `Resumo`, virou `[PROCESSO]`; os números de outros processos citados como jurisprudência foram
> mantidos. Cada registro foi conferido. Nomes de magistrados
> e de órgãos públicos (tribunais, Ministério Público, União, municípios, agências) foram
> mantidos. Na coluna `resumo` (tokens e tempo), o modelo virou um rótulo curto. Os documentos
> foram sorteados (semente fixa) entre os do conjunto de teste com extração válida nas cinco
> fontes. Decisões judiciais não têm proteção de direito autoral (Lei 9.610/98, art. 8º, IV).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/summa/exemplos.ipynb)

O notebook [`exemplos.ipynb`](exemplos.ipynb) apresenta os conjuntos (professor, réplicas de
calibração e protocolo b), a estrutura das extrações e a anonimização, e executa as duas etapas
abaixo; pode ser executado localmente ou no **Google Colab** (a primeira célula baixa o
repositório e instala o `lb-ds`).

## Por que réplicas?

d1, d1a e d1b são o **mesmo** protocolo de treinamento executado três vezes. Como não deveriam
diferir, a variação entre eles mede o ruído de execução. A ROPE (região de equivalência
prática) das métricas automáticas é calibrada nesse ruído: é a menor margem sob a qual **todos**
os pares de réplicas saem equivalentes. Depois, essa margem é usada para comparar protocolos
diferentes: qualquer diferença menor que ela não se distingue do ruído de reexecução.

## Etapa 1 — calibrar a ROPE (nesta pasta)

```bash
lbds-comparar 01_calibrar_rope.yaml
```

Em `compara/calibracao/bayesiana/analise_bayesiana.md`, na tabela de cada campo, a coluna
**"ROPE Mín. (Eq)"** dá, para cada par de réplicas, a menor ROPE que o tornaria equivalente
(limiar 0,95). A ROPE calibrada é o **maior** valor entre os pares:

| Campo (ROUGE-L) | D1 × D1a | D1 × D1b | D1a × D1b | ROPE calibrada |
|---|---|---|---|---|
| Likert | 0,0354 | 0,0609 | 0,0420 | **0,0609** |
| MetaDados | 0,0845 | 0,0707 | 0,0790 | **0,0845** |

`Likert` e `MetaDados` são **campos virtuais** (`campos_virtuais` no YAML). `Likert` agrupa o
conteúdo jurídico que o juiz LLM avalia no experimento, e `MetaDados` agrupa normas e
jurisprudência. O aviso sobre "notas do juiz LLM" é esperado: este exemplo usa só as métricas
automáticas.

## Etapa 2 — comparar b com as réplicas de d1

`02_comparar_b_d1.yaml` usa as ROPEs do **experimento completo**, calibradas pelo mesmo fluxo
da etapa 1 sobre os 3.948 documentos de teste: **0,0153** (Likert) e **0,0179** (MetaDados). As
ROPEs calibradas neste exemplo (0,0609 e 0,0845) estão no YAML como alternativa comentada e podem
substituí-las, mas, com só 20 documentos, são margens largas e pouco representativas. Em qualquer
caso, a transcrição manual é proposital: a margem fica fixada antes de se olhar a comparação de
interesse (pré-registro).

```bash
lbds-comparar 02_comparar_b_d1.yaml
```

Em `compara/b_d1/`:

- `estatisticas/`: Friedman, Nemenyi (diagrama de diferença crítica) e Wilcoxon com correção de Holm;
- `bayesiana/`: heatmaps, gráfico de diferenças e varredura de sensibilidade da ROPE;
- `summa_b_d1.xlsx` / `.csv`: métricas por documento, protocolo e campo.

Resultado no campo Likert (ROUGE-L, ROPE 0,0153): neste recorte, b sai **superior** a d1 e a
d1a, e o par b × d1b fica incerto. Os pares de réplicas também ficam **incertos**: com 20
documentos, a evidência não basta para afirmar equivalência numa margem tão estreita. No
experimento completo, eles são equivalentes. Trocando pela ROPE calibrada no exemplo (0,0609), as
réplicas passam a sair equivalentes por construção e os pares b × d1* ficam incertos.

> **Os números não são os da dissertação.** O recorte de 20 documentos e as métricas da
> instalação base (ROUGE-L, em vez de BERTScore) servem para demonstrar o fluxo, não para
> reproduzir os resultados.

Com `pip install "lb-ds[bert]"`, descomente as métricas `bertscore`/`sbert_medio` nos dois YAMLs
para usar o desenho de métricas do experimento original (modelo jurídico `stjiris`, ~1,3 GB).

← [Voltar ao índice de exemplos](../README.md)
