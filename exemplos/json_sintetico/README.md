# Exemplo JSON sintético — extração estruturada de contratos fictícios

> ⚠️ **Dados fictícios.** Empresas, órgãos, valores, datas e textos foram inventados por
> `gerar_dados.py` (semente fixa). Nenhum documento real é usado.

Cada documento é um contrato curto. A extração esperada é um JSON:

```json
{"tipo": "Contrato de prestação de serviços",
 "partes": ["Universidade Fictícia do Norte", "Iota Saúde Ltda."],
 "valor": "R$ 694.100,00", "data_assinatura": "2024-11-28",
 "vigencia_meses": "6", "objeto": "prestação de serviços de limpeza e conservação predial"}
```

| Pasta / arquivo | Conteúdo |
|---|---|
| `dados/documentos.csv` | `id`, `texto` — os 40 contratos fictícios |
| `dados/gabarito.parquet` | extração correta (formato `chave`, `resposta`, `resumo`, `erro`) |
| `saidas/modelo_{preciso,medio,fraco}.parquet` | extrações simuladas com 5%, 30% e 60% de chance de erro por campo |
| `prompt_extracao.txt`, `01_extrair.yaml` | extração com um modelo real (opcional — API ou GPU) |
| `02_comparar.yaml` | comparação campo a campo + estatística |

Os erros simulados são: parte omitida ou inventada, dígito trocado no valor, dia trocado na
data, objeto resumido, tipo genérico e, no `fraco`, campos ausentes.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/json_sintetico/exemplos.ipynb)

O notebook [`exemplos.ipynb`](exemplos.ipynb) apresenta os contratos fictícios, as extrações
simuladas e executa a comparação abaixo; pode ser executado localmente ou no **Google Colab**
(a primeira célula baixa o repositório e instala o `lb-ds`).

## Passo a passo (nesta pasta)

```bash
python gerar_dados.py              # opcional: os arquivos já estão versionados
lbds-extrair 01_extrair.yaml       # opcional: extrai com um modelo real (gera saidas/modelo_api.parquet)
lbds-comparar 02_comparar.yaml
```

A configuração mostra como escolher a métrica **por campo**:

```yaml
campos:
  rouge_l: ["(global)", "objeto"]   # (global) = o JSON inteiro
  rouge_1: ["partes"]               # listas
  levenshtein: ["tipo", "valor", "data_assinatura", "vigencia_meses"]
```

Resultado esperado (ROUGE-L do JSON inteiro): `preciso` 0,991 > `medio` 0,947 > `fraco` 0,858.
A estatística em `compara/analises/estatisticas/` e `compara/analises/bayesiana/` indica quais
diferenças entre os modelos são significativas ou praticamente equivalentes (ROPE).

← [Voltar ao índice de exemplos](../README.md)
