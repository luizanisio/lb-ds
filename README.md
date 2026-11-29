# lb-ds

**Extração estruturada em lote com LLMs, comparação multi-métrica de extrações e validação
de juízes LLM contra avaliadores humanos.**

> Esse pacote é parte de um experimento de mestrado em fase de finalização. Os códigos utilizados no treinamento do experimento se encontram no repositório [`llms`](https://github.com/luizanisio/llms).

*Batch structured extraction with LLMs (remote APIs or local vLLM), multi-metric comparison
of JSON/text extractions against a reference (ROUGE, Levenshtein, BERTScore, SBERT) with
frequentist and Bayesian statistics (Friedman/Nemenyi, Wilcoxon-Holm, baycomp/ROPE), and
validation of LLM-as-a-judge Likert ratings against human experts (weighted κ, calibrated ROPE).*

> This package is part of a master's experiment in the final phase. The code used to train the experiment can be found in the [`llms`](https://github.com/luizanisio/llms) repository.

| Ferramenta | Para quê |
|---|---|
| `lbds-extrair` | Roda um prompt sobre milhares de documentos via API remota (OpenRouter `or:`, Together `tg:`, Maritaca `mt:`, servidor vLLM/compatível com OpenAI `vl:`, OpenAIA `oa:`) ou vLLM local, com retomada automática e saída em parquet |
| `lbds-comparar` | Compara as extrações de vários modelos com um gabarito, campo a campo e com métricas diferentes por campo; gera planilha, gráficos, estatística frequentista e bayesiana e divisões de treino por dificuldade |
| `lbds-avaliar` | Consolida avaliações Likert (1–4) de grupos de avaliadores (rodadas de um juiz LLM ou especialistas humanos) e decide se o juiz está validado |
| `lbds-ambiente` | Verifica pacotes (versões e import), GPU/CUDA e variáveis de ambiente, e mostra o que instalar |
| `lbds-exemplos` | Baixa a pasta [`exemplos/`](exemplos/) do GitHub para a pasta local, sem precisar de `git clone` |

Todas aceitam o YAML como argumento posicional ou `--config` e também rodam como
`python -m lbds <extrair|comparar|avaliar|ambiente|exemplos>`.

## Instalação

```bash
pip install lb-ds                 # base leve, sem PyTorch: APIs remotas (OpenRouter etc.), ROUGE/Levenshtein, estatística
pip install "lb-ds[bert]"         # + BERTScore e SBERT (instala torch/transformers)
pip install "lb-ds[vllm]"         # + extração local em GPU com vLLM
pip install "lb-ds[apis-extras]"  # + SDK do Together (prefixo tg:)
pip install "lb-ds[completo]"     # tudo acima
```

Enquanto o pacote não estiver publicado no PyPI, instale direto do GitHub:

```bash
pip install git+https://github.com/luizanisio/lb-ds.git
# (ou com extras, ex.:
pip install "lb-ds[bert] @ git+https://github.com/luizanisio/lb-ds.git"
```

Python ≥ 3.10. Em um ambiente que já tem torch/vLLM configurados para a GPU (por exemplo, um
ambiente de treinamento), instale **sem extras** para não alterar esse stack.

Sem instalar (modo base): `uvx --from lb-ds lbds-comparar config.yaml`.

### Verificando o ambiente

```bash
lbds-ambiente                  # base + estado dos extras, GPU e variáveis de ambiente
lbds-ambiente --extras bert    # exige também o extra [bert] (ou: vllm, apis-extras, todos)
lbds-ambiente --json           # saída para automação
```

O verificador compara a versão instalada de cada pacote com a mínima do `pyproject.toml` e a
versão com que o lb-ds foi validado, testa o import de cada um (em subprocesso, com tempo limite),
mostra GPU/CUDA e indica quais variáveis de ambiente estão definidas, **sem exibir seus valores**.
No fim, lista os comandos `pip` para corrigir o que faltar. Código de saída: 0 = ok, 1 = problema
na base, 2 = problema em extra exigido. Se uma CLI falhar por dependência ausente, ela sugere rodar
o `lbds-ambiente`.

Para incluir um pacote ou mudar uma versão mínima, edite só o `pyproject.toml`. Nomes de import,
versões testadas, dicas e variáveis verificadas ficam em `src/lbds/ambiente_config.py`.

## Passo a passo com os exemplos

Os exemplos em [`exemplos/`](exemplos/) cobrem todas as etapas, e as etapas sem API rodam
offline. Com o pacote instalado, baixe-os sem clonar o repositório:

```bash
lbds-exemplos                      # cria ./exemplos com todos os exemplos
lbds-exemplos meus_exemplos --exemplo summa --exemplo puil   # pasta e exemplos escolhidos
```

O comando baixa os exemplos da tag da versão instalada (`v<versão>`) e, se ela não existir,
do ramo `main`. Não sobrescreve uma pasta com arquivos sem `--forcar`.

| Exemplo | O que mostra | Colab |
|---|---|---|
| [`exemplos/puil/`](exemplos/puil/) | respostas em **texto livre** de 3 modelos ajustados, comparação com o gabarito, juiz LLM e validação do juiz (avaliações sintéticas) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/puil/exemplos.ipynb) |
| [`exemplos/json_sintetico/`](exemplos/json_sintetico/) | extração de **JSON estruturado** (contratos fictícios), com métrica escolhida por campo | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/json_sintetico/exemplos.ipynb) |
| [`exemplos/summa/`](exemplos/summa/) | 20 acórdãos reais do STJ (sem dados pessoais de partes): **calibração da ROPE por réplicas** de treino e comparação entre protocolos com a ROPE calibrada | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/summa/exemplos.ipynb) |
| [`exemplos/scripts/`](exemplos/scripts/) | **métricas neurais** (BERTScore e SBERT) em textos e JSONs, comparadas ao ROUGE; requer o extra `[bert]` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/scripts/exemplos.ipynb) |

Cada pasta tem um `exemplos.ipynb` que apresenta os dados e executa as etapas, e que abre direto
no Google Colab (a primeira célula baixa o repositório e instala o pacote). Os notebooks são só
exemplos visuais: na máquina local, os mesmos passos rodam pela linha de comando indicada no
cabeçalho de cada um.


```bash
lbds-exemplos && cd exemplos/puil     # ou: git clone https://github.com/luizanisio/lb-ds && cd lb-ds/exemplos/puil

# 1. Extração (opcional: requer uma chave de API, ex.: OpenRouter, ou GPU)
lbds-extrair 01_extrair.yaml --prompt        # só mostra o prompt montado
lbds-extrair 01_extrair.yaml

# 2. Comparação com o gabarito + 3. estatística, gráficos e planilha
lbds-comparar 02_comparar.yaml
lbds-comparar 02_comparar.yaml --estatisticas    # refaz só a estatística

# 4. Juiz LLM (opcional: requer API)
(cd 03_juiz && python gerar_entrada_juiz.py && lbds-extrair 03_juiz.yaml)

# 5. Validação do juiz contra os humanos (dados sintéticos de demonstração)
lbds-avaliar --base avaliacoes_sinteticas \
    --grupos preciso:llm juiz:llm leniente:llm humanos:humano --bayes --saida analise_avaliacoes
```

Para começar um projeto novo, gere YAMLs comentados:

```bash
lbds-extrair --init minha_extracao.yaml
lbds-comparar --init minha_comparacao.yaml            # entradas em parquet/csv
lbds-comparar --init minha_comparacao.yaml --formato pasta   # entradas em pastas de JSON
```

## Configuração

- **Chaves de API e caches**: arquivo `.env` (modelo em [`.env.example`](.env.example)), procurado
  nesta ordem: `--env ARQUIVO`, variável `LBDS_ENV_FILE`, a pasta do YAML e as acima dela, o
  diretório atual e os acima dele, `~/.config/lbds/.env`. Os valores do `.env` sobrescrevem
  variáveis de mesmo nome já exportadas no ambiente.
- **Caminhos**: relativos à pasta do YAML. `misc.pastas_base` aceita uma lista de pastas
  alternativas (a primeira que existir é usada), o que permite usar um mesmo YAML em várias
  máquinas.
- **Formatos de entrada e saída**: [`docs/formatos_e_yaml.md`](docs/formatos_e_yaml.md).

## Documentação

| Documento | Conteúdo |
|---|---|
| [`docs/formatos_e_yaml.md`](docs/formatos_e_yaml.md) | contrato de dados de cada ferramenta e regras comuns |
| [`docs/comparar_extracoes.md`](docs/comparar_extracoes.md) | comparação, métricas, estatística frequentista e bayesiana |
| [`docs/realizar_avaliacoes.md`](docs/realizar_avaliacoes.md) | validação Likert: grupos, gate, ROPE calibrada, saídas |
| [`docs/regras_campos_vazios.md`](docs/regras_campos_vazios.md) | como campos vazios ou ausentes são pontuados |
| [`docs/util_bertscore.md`](docs/util_bertscore.md) | BERTScore com cache e janela deslizante |
| [`docs/util_est_bayesiana_heatmap.md`](docs/util_est_bayesiana_heatmap.md) | leitura dos heatmaps bayesianos |

## Uso como biblioteca

```python
from lbds.comparacao.json_analise import JsonAnalise
from lbds.comparacao.bayesiana import matriz_pares, heatmap
from lbds.avaliacao.pipeline import calibrar_rope
from lbds.extracao.clientes_api import get_resposta
```

Importar os módulos não carrega torch nem vLLM. As dependências pesadas só são carregadas
quando uma métrica neural ou o motor vLLM é usado, e a mensagem de erro indica o extra que
falta instalar.

## Reprodutibilidade

- Cada execução registra a versão do lb-ds (e o commit, quando instalado de um clone).
- Para reproduzir resultados publicados, fixe a versão exata: `lb-ds==X.Y.Z`.
- Testes: `pip install -e ".[dev]" && pytest` (os testes marcados `bert` exigem o extra
  `[bert]` e são pulados sem ele).

## Origem

Este pacote foi extraído do projeto de pesquisa [`llms`](https://github.com/luizanisio/llms)
(fine-tuning e avaliação de LLMs para extração de informações jurídicas), a partir do commit
`c33e9ce`. O código anterior à separação permanece naquele repositório, na tag `pre-lbds`.
O projeto `llms` mantém o pipeline de treinamento e usa este pacote para extração, comparação
e avaliação.

## Citação

Veja [`CITATION.cff`](CITATION.cff).

## Licença

MIT — veja [`LICENSE`](LICENSE).
