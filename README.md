# lb-ds

Pacote de apoio a experimentos com LLMs voltado para treinamento (LoRA/QLoRA, Full FT e
curriculum), extração estruturada em lote, comparação multi-métrica de extrações contra um
gabarito e validação de juízes LLM frente a avaliadores humanos.

> Este pacote faz parte de um experimento de mestrado em fase de finalização. Os YAMLs, os dados e os resultados dos experimentos encontram-se no repositório [`llms`](https://github.com/luizanisio/llms).

*Research package for LLM fine-tuning (LoRA/QLoRA, full fine-tuning, curriculum learning),
batch structured extraction with LLMs (remote APIs or local vLLM), multi-metric comparison of JSON/text extractions against a reference (ROUGE, Levenshtein,
BERTScore, SBERT) with frequentist and Bayesian statistics (Friedman/Nemenyi,
Wilcoxon-Holm, baycomp/ROPE), and validation of LLM-as-a-judge Likert ratings against
human experts (weighted κ, calibrated ROPE).*

> *Developed as part of a master's thesis experiment in its final stage. The experiment configurations, data and results are available in the [`llms`](https://github.com/luizanisio/llms) repository.*

**🧪 Pipeline de pesquisa**

| Etapa | Ferramenta | Para quê |
|---|---|---|
| 1 | 📥 `lbds-extrair` | Aplica um prompt em lote sobre conjuntos de documentos via API remota (OpenRouter `or:`, Together `tg:`, Maritaca `mt:`, servidor vLLM/compatível com OpenAI `vl:`, OpenAIA `oa:`) ou vLLM local, com retomada automática e saída em parquet |
| 2 | 📊 `lbds-comparar` | Compara as extrações de vários modelos com um gabarito, campo a campo e com métricas diferentes por campo; gera planilha, gráficos, estatística frequentista e bayesiana e divisões de treino por dificuldade |
| 3 | ⚖️ `lbds-avaliar` | Consolida avaliações Likert (1–4) de grupos de avaliadores (rodadas de um juiz LLM ou especialistas humanos) e verifica os critérios de validação do juiz |

`lbds-extrair` e `lbds-comparar` recebem o YAML como argumento posicional ou `--config`;
`lbds-avaliar` é configurado por parâmetros de linha de comando.

**🏋️ Treinamento** (extra `[treino]`, GPU NVIDIA)

| Comando | Para quê |
|---|---|
| 🏋️ `lbds-treinar` | Fine-tuning configurado por YAML: LoRA/QLoRA e Full FT, curriculum em etapas, descongelamento progressivo e modo fusão, com checkpoints, retomada, relatórios e gráficos do treino |
| 🔮 `lbds-predizer` | Informações e estatísticas do treino, predições com HF, vLLM ou Ollama e merge LoRA + base |

As duas recebem o YAML como argumento posicional ou `--config`. O modelo treinado pode ser
usado pelo `lbds-extrair` (vLLM local) para gerar as extrações que o `lbds-comparar` avalia.

**🛠️ Ambiente e exemplos**

| Comando | Para quê |
|---|---|
| 🩺 `lbds-ambiente` | Verifica pacotes (versões e import), GPU/CUDA e variáveis de ambiente, e mostra o que instalar |
| 📦 `lbds-exemplos` | Copia a pasta [`exemplos/`](https://github.com/luizanisio/lb-ds/tree/main/exemplos/) do GitHub para um diretório local, sem precisar clonar o repositório |

Todas também rodam como `python -m lbds <extrair|comparar|treinar|predizer|avaliar|ambiente|exemplos>`.

## ⚙️ Instalação

```bash
pip install lb-ds                 # base leve, sem PyTorch: APIs remotas (OpenRouter etc.), ROUGE/Levenshtein, estatística
pip install "lb-ds[bert]"         # + BERTScore e SBERT (instala torch/transformers)
pip install "lb-ds[vllm]"         # + extração local em GPU com vLLM
pip install "lb-ds[apis-extras]"  # + SDK do Together (prefixo tg:)
pip install "lb-ds[treino]"       # + treinamento (transformers, peft, trl...; instale antes o PyTorch com CUDA)
pip install "lb-ds[completo]"     # todos os extras acima
```

O extra `[treino]` não instala o PyTorch: instale antes a build com CUDA adequada à GPU
(ex.: `pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128`), senão o pip pode
trazer uma build só para CPU. Com o vLLM no mesmo ambiente (`[vllm]` ou `[completo]`), use a versão do
torch que ele exige (o vLLM 0.18.1 exige `torch==2.10.0`). O `liger-kernel` (recomendado) e o `flash-attn` (opcional) também
ficam de fora; o [`docs/treinamento.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento.md) traz os comandos.

Sem restrições, o pip instala as versões mais recentes do vLLM, do torch e do pandas, que podem não ter
sido testadas com o lb-ds. Para instalar o stack validado, gere as versões testadas e passe-as ao pip
(`--constraints` existe a partir da versão 0.2.1):

```bash
lbds-ambiente --constraints restricoes.txt
pip install "lb-ds[completo]" -c restricoes.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Versão de desenvolvimento (direto do GitHub):

```bash
pip install git+https://github.com/luizanisio/lb-ds.git
# Com extras (ex.: métricas neurais BERTScore/SBERT):
pip install "lb-ds[bert] @ git+https://github.com/luizanisio/lb-ds.git"
```

Python ≥ 3.10. Em um ambiente que já tem torch/vLLM configurados para a GPU (por exemplo, um
ambiente de treinamento), instale **sem extras** para não alterar esse stack.

Execução pontual sem instalação fixa (modo base): `uvx --from lb-ds lbds-comparar config.yaml`.

### Verificando o ambiente

```bash
lbds-ambiente                  # base + estado dos extras, GPU e variáveis de ambiente
lbds-ambiente --extras bert    # exige também o extra [bert] (ou: vllm, apis-extras, treino, todos)
lbds-ambiente --extras treino  # perfil de treino: pacotes, GPU, backends SDPA e variáveis do treino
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

## 📂 Exemplos

Os exemplos em [`exemplos/`](https://github.com/luizanisio/lb-ds/tree/main/exemplos/) (veja o índice em [`exemplos/README.md`](https://github.com/luizanisio/lb-ds/blob/main/exemplos/README.md)) cobrem todas as etapas, e as etapas sem API rodam
offline. Com o pacote instalado, baixe-os sem clonar o repositório:

```bash
lbds-exemplos                      # cria ./exemplos com todos os exemplos
lbds-exemplos meus_exemplos --exemplo summa --exemplo puil   # pasta e exemplos escolhidos
```

O comando baixa os exemplos da tag da versão instalada (`v<versão>`) e, se ela não existir,
do ramo `main`. Não sobrescreve uma pasta com arquivos sem `--forcar`.

| Exemplo | O que mostra | Colab |
|---|---|---|
| [`exemplos/puil/`](https://github.com/luizanisio/lb-ds/tree/main/exemplos/puil/) | respostas em **texto livre** de 3 modelos ajustados, comparação com o gabarito, juiz LLM e validação do juiz (avaliações sintéticas) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/puil/exemplos.ipynb) |
| [`exemplos/json_sintetico/`](https://github.com/luizanisio/lb-ds/tree/main/exemplos/json_sintetico/) | extração de **JSON estruturado** (contratos fictícios), com métrica escolhida por campo | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/json_sintetico/exemplos.ipynb) |
| [`exemplos/summa/`](https://github.com/luizanisio/lb-ds/tree/main/exemplos/summa/) | 20 acórdãos reais do STJ (sem dados pessoais de partes): **calibração da ROPE por réplicas** de treino e comparação entre protocolos com a ROPE calibrada | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/summa/exemplos.ipynb) |
| [`exemplos/scripts/`](https://github.com/luizanisio/lb-ds/tree/main/exemplos/scripts/) | **métricas neurais** (BERTScore e SBERT) em textos e JSONs, comparadas ao ROUGE; requer o extra `[bert]` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/scripts/exemplos.ipynb) |

Cada pasta contém um `exemplos.ipynb` que apresenta os dados e executa as etapas, podendo ser
executado localmente ou no Google Colab (a primeira célula baixa o repositório e instala o pacote).
Os notebooks servem como roteiro visual: em uso local ou em lote, os mesmos passos rodam pela
linha de comando indicada em cada exemplo.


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

Para iniciar uma nova configuração, é possível gerar arquivos YAML comentados:

```bash
lbds-extrair --init minha_extracao.yaml
lbds-comparar --init minha_comparacao.yaml            # entradas em parquet/csv
lbds-comparar --init minha_comparacao.yaml --formato pasta   # entradas em pastas de JSON
```

## Configuração

- **Chaves de API e caches**: arquivo `.env` (modelo em [`.env.example`](https://github.com/luizanisio/lb-ds/blob/main/.env.example)), procurado
  nesta ordem: `--env ARQUIVO`, variável `LBDS_ENV_FILE`, a pasta do YAML e as acima dela, o
  diretório atual e os acima dele, `~/.config/lbds/.env`. Os valores do `.env` sobrescrevem
  variáveis de mesmo nome já exportadas no ambiente.
- **Caminhos**: relativos à pasta do YAML. `misc.pastas_base` aceita uma lista de pastas
  alternativas (a primeira que existir é usada), o que permite usar um mesmo YAML em várias
  máquinas.
- **Formatos de entrada e saída**: [`docs/formatos_e_yaml.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/formatos_e_yaml.md).

## 📚 Documentação

Índice com exemplos de figuras e resumo das estatísticas: [`docs/README.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/README.md).

| Documento | Conteúdo |
|---|---|
| [`docs/formatos_e_yaml.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/formatos_e_yaml.md) | contrato de dados de cada ferramenta e regras comuns |
| [`docs/comparar_extracoes.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/comparar_extracoes.md) | comparação, métricas, estatística frequentista e bayesiana |
| [`docs/realizar_avaliacoes.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/realizar_avaliacoes.md) | validação Likert: grupos, gate, ROPE calibrada, saídas |
| [`docs/regras_campos_vazios.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/regras_campos_vazios.md) | como campos vazios ou ausentes são pontuados |
| [`docs/util_bertscore.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/util_bertscore.md) | BERTScore com cache e janela deslizante |
| [`docs/util_est_bayesiana_heatmap.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/util_est_bayesiana_heatmap.md) | leitura dos heatmaps bayesianos |
| [`docs/treinamento.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento.md) | treinamento e predição: YAML, curriculum, LoRA/Full FT, VRAM |
| [`docs/treinamento_unfreeze_fusao.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento_unfreeze_fusao.md) | descongelamento progressivo e modo fusão |
| [`docs/treinamento_ollama.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento_ollama.md) | exportação do modelo treinado para o Ollama |

## Uso como biblioteca

```python
from lbds.comparacao.json_analise import JsonAnalise
from lbds.comparacao.bayesiana import matriz_pares, heatmap
from lbds.avaliacao.pipeline import calibrar_rope
from lbds.extracao.clientes_api import get_resposta
```

Importar os módulos não carrega torch nem vLLM. As dependências pesadas só são carregadas
quando uma métrica neural, o motor vLLM ou o motor de treino (`lbds.treinamento.trainer`) é
usado, e a mensagem de erro indica o extra que falta instalar.

## 🔁 Reprodutibilidade

- Cada execução registra a versão do lb-ds (e o commit, quando instalado de um clone).
- Para reproduzir resultados publicados, fixe a versão exata: `lb-ds==X.Y.Z`. As mudanças de cada
  versão estão no [`CHANGELOG.md`](https://github.com/luizanisio/lb-ds/blob/main/CHANGELOG.md).
- Testes: `pip install -e ".[dev]" && pytest` (os testes marcados `bert` exigem o extra
  `[bert]` e são pulados sem ele).

## Origem

Este pacote foi extraído do projeto de pesquisa [`llms`](https://github.com/luizanisio/llms)
(fine-tuning e avaliação de LLMs para extração de informações jurídicas), a partir do commit
`c33e9ce`. O código anterior à separação permanece naquele repositório, na tag `pre-lbds`.
Na versão 0.2.0, o pipeline de treinamento (`src/treinar*.py` do `llms`, até a tag
`pre-lbds-treino`) passou a fazer parte deste pacote como `lbds.treinamento`. O projeto `llms`
mantém os YAMLs, o preparo dos corpora e os resultados dos experimentos.

## Citação

Veja [`CITATION.cff`](https://github.com/luizanisio/lb-ds/blob/main/CITATION.cff).

## Licença

MIT — veja [`LICENSE`](https://github.com/luizanisio/lb-ds/blob/main/LICENSE).

## Desenvolvimento e uso de IA

Este pacote foi concebido e desenvolvido pelo autor ao longo de 2025 e 2026. Modelos de
fronteira de IA generativa foram empregados como ferramenta auxiliar para revisar, refinar
e contribuir para a estabilidade e a consistência do código e da documentação, especialmente
nas etapas finais antes da publicação.

*This package was designed and developed by the author across 2025 and 2026. Frontier
generative AI models were used as an auxiliary tool to review, refine, and support the
stability and consistency of the code and documentation, particularly in the final stages
prior to publication.*
