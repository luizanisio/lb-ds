# Exemplos do lb-ds

Esta pasta reúne exemplos executáveis das etapas do pacote (`lbds-extrair`, `lbds-comparar`,
`lbds-avaliar` e uso via API Python). As etapas de comparação e avaliação rodam **offline**
com os arquivos já versionados; apenas a extração/juiz via API ou GPU e o exemplo `scripts/`
(extra `[bert]`) exigem recursos adicionais.

## 📂 Catálogo de exemplos

| Exemplo | O que demonstra | Ferramentas | Requisitos | Colab |
|---|---|---|---|---|
| [`puil/`](puil/) | Respostas em **texto livre** (100 perguntas PUIL) de 3 modelos ajustados, comparação com gabarito, juiz LLM e validação do juiz com avaliações Likert sintéticas | `lbds-extrair`, `lbds-comparar`, `lbds-avaliar` | Base (offline); API opcional para extração/juiz | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/puil/exemplos.ipynb) |
| [`json_sintetico/`](json_sintetico/) | Extração de **JSON estruturado** (40 contratos fictícios) com escolha de métrica por campo | `lbds-extrair`, `lbds-comparar` | Base (offline); API opcional para extração | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/json_sintetico/exemplos.ipynb) |
| [`summa/`](summa/) | 20 acórdãos reais do STJ (sem dados pessoais de partes): **calibração da ROPE por réplicas** de treino e comparação entre protocolos com a ROPE calibrada | `lbds-comparar` | Base (offline); `[bert]` opcional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/summa/exemplos.ipynb) |
| [`scripts/`](scripts/) | **Métricas neurais** (BERTScore e SBERT, incluindo modelo jurídico `stjiris`) comparadas ao ROUGE em textos e JSONs | API Python (`lbds.comparacao`) | Extra `[bert]` (baixa modelos do HuggingFace) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/scripts/exemplos.ipynb) |

## 🧭 Como navegar

- **Fluxo completo (texto livre, juiz LLM e validação Likert)** → [`puil/`](puil/)
- **Extração em JSON estruturado com métricas diferentes por campo** → [`json_sintetico/`](json_sintetico/)
- **Calibração da ROPE por réplicas e análise bayesiana em dados jurídicos reais** → [`summa/`](summa/)
- **Comparação isolada de métricas neurais (BERTScore e SBERT × ROUGE)** → [`scripts/`](scripts/)

## ▶️ Como executar

- **Linha de comando**: entre na subpasta desejada e siga o `README.md` local (os caminhos nos arquivos YAML são relativos à pasta do exemplo).
- **Notebook**: cada subpasta inclui um `exemplos.ipynb`, que pode ser executado localmente ou no **Google Colab** (a primeira célula baixa o repositório e instala o pacote).
- **Sem clonar o repositório**: com o `lb-ds` instalado, o comando `lbds-exemplos` copia esta pasta para um diretório local (ou use `lbds-exemplos --exemplo summa` para baixar apenas os exemplos escolhidos).

## ⚠️ Nota sobre os dados

- **Dados reais/anonimizados**: [`puil/`](puil/) traz perguntas e respostas públicas sobre PUIL; [`summa/`](summa/) traz um recorte de 20 acórdãos do STJ com remoção de `Partes` e anonimização de identificadores privados.
- **Dados sintéticos/fictícios**: [`json_sintetico/`](json_sintetico/) e [`puil/avaliacoes_sinteticas/`](puil/avaliacoes_sinteticas/) contêm dados gerados artificialmente (com semente fixa) para demonstrar os formatos e o comportamento das métricas e do gate de validação.
- Os exemplos ilustram o fluxo metodológico do pacote e não reproduzem os números finais da dissertação.

---

Veja o [README principal](../README.md) para instalação e visão geral, ou a [documentação](../docs/README.md) para detalhes sobre formatos, métricas e estatística.
