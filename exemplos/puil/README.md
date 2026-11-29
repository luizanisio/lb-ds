# Exemplo PUIL — respostas em texto livre e validação de juiz LLM

Perguntas curtas sobre o Pedido de Uniformização de Interpretação de Lei (PUIL), com
respostas de referência e as predições de três versões de um **Qwen2.5-1.5B-Instruct**
ajustado no mini experimento do projeto [`llms`](https://github.com/luizanisio/llms)
(`full`, `lora` e `etapas`). São 100 perguntas, sem dados pessoais.

| Pasta / arquivo | Conteúdo |
|---|---|
| `dados/entrada_puil.csv` | `id`, `prompt` (pergunta) |
| `dados/saida_puil.csv` | `id`, `completion` (resposta de referência — gabarito) |
| `saidas/*.parquet` | predições dos 3 modelos no formato do `lbds-extrair` (`chave`, `resposta`, `resumo`, `erro`) |
| `01_extrair.yaml` | extração com um novo modelo (opcional — API ou GPU) |
| `02_comparar.yaml` | comparação contra o gabarito + estatística |
| `03_juiz/` | prompt e configuração de um juiz LLM (opcional — API) |
| `avaliacoes_sinteticas/` | ⚠️ avaliações Likert **sintéticas** para demonstrar o `lbds-avaliar` |

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/puil/exemplos.ipynb)

O notebook [`exemplos.ipynb`](exemplos.ipynb) apresenta os dados e executa as etapas abaixo; pode ser
executado localmente ou no **Google Colab** (a primeira célula baixa o repositório e instala o
`lb-ds`).

Todos os comandos abaixo são executados **nesta pasta**.

## 1. Extração (opcional)

```bash
lbds-extrair 01_extrair.yaml --prompt   # mostra o prompt do 1º item, sem chamar o modelo
lbds-extrair 01_extrair.yaml            # requer uma chave de API (ex.: OpenRouter) ou GPU (vLLM)
```

## 2. Comparação com o gabarito

```bash
lbds-comparar 02_comparar.yaml
```

Gera em `compara/analises/`: a planilha `comparacao_puil.xlsx` e o CSV por documento,
gráficos (`graficos/`), estatística frequentista (`estatisticas/`: Friedman, Nemenyi/CD,
Wilcoxon + Holm), bayesiana (`bayesiana/`: heatmaps, ROPE, sensibilidade) e divisões de
treino por dificuldade (`divisoes/`). Para refazer só a estatística, os gráficos ou a
planilha: `lbds-comparar 02_comparar.yaml --estatisticas` (ou `--graficos`, `--planilha`).

As métricas da instalação base são ROUGE e Levenshtein. Com `pip install "lb-ds[bert]"`,
descomente `bertscore` e `sbert_medio` no YAML.

## 3. Juiz LLM (opcional)

```bash
cd 03_juiz
python gerar_entrada_juiz.py   # 300 prompts: 100 perguntas × 3 modelos
lbds-extrair 03_juiz.yaml      # uma rodada; repita com saida juiz_02/, juiz_03/ (requer API)
```

A chave de cada avaliação segue o formato `<id>_<fonte>`, com o id **sem** `_`
(`puil_043` → `puil043_lora`).

## 4. Validação do juiz contra avaliadores humanos

> ⚠️ **Dados sintéticos.** `avaliacoes_sinteticas/` foi gerada por
> `gerar_avaliacoes_sinteticas.py` (semente fixa) a partir do ROUGE-L real de cada resposta,
> com ruído: três "humanos", um juiz bem alinhado (`preciso`), um razoável (`juiz`) e um que
> superestima as notas (`leniente`). **Não são avaliações reais** — servem para mostrar o fluxo.

```bash
lbds-avaliar --base avaliacoes_sinteticas \
    --grupos preciso:llm juiz:llm leniente:llm humanos:humano --bayes --saida analise_avaliacoes
```

O relatório `analise_avaliacoes/validacao.md` mostra os três desfechos possíveis do gate:

| Juiz | κw | Status |
|---|---|---|
| `preciso` | 0,89 | ✅ VALIDADO |
| `juiz` | 0,86 | 🟡 VALIDADO COM RESSALVA (equivalência inconclusiva na decisão) |
| `leniente` | 0,55 | ❌ NÃO VALIDADO (concordância fraca e viés de +0,8 ponto) |

A ROPE é calibrada pela divergência entre os próprios especialistas humanos. Veja
[`docs/realizar_avaliacoes.md`](../../docs/realizar_avaliacoes.md) para os critérios.

← [Voltar ao índice de exemplos](../README.md)
