# Exemplos de métricas neurais — BERTScore e SBERT

Scripts que mostram como o BERTScore e a similaridade SBERT (no estilo BERTScore) comparam textos
e JSONs, ao lado do ROUGE. Requer o extra `[bert]`, e os modelos são baixados do HuggingFace na
primeira execução (algumas centenas de MB).

| Arquivo | Conteúdo |
|---|---|
| `comparar_bert_rouge.py` | compara BERTScore (padrão e modelo jurídico `stjiris`) com ROUGE em pares de frases |
| `sbert_textos_juridicos.py` | compara modelos SBERT (`pequeno`, `medio`, `grande` e `stjiris`) em textos e JSONs jurídicos |

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/lb-ds/blob/main/exemplos/scripts/exemplos.ipynb)

O notebook [`exemplos.ipynb`](exemplos.ipynb) executa as comparações abaixo e mostra os resultados
lado a lado; pode ser executado localmente ou no **Google Colab** (a primeira célula baixa o
repositório e instala o `lb-ds[bert]`, e uma GPU no Colab acelera a execução).

## Execução local (nesta pasta)

```bash
pip install "lb-ds[bert]"
python comparar_bert_rouge.py       # BERTScore (padrão e jurídico) × ROUGE
python sbert_textos_juridicos.py    # SBERT em textos e JSONs jurídicos
```

← [Voltar ao índice de exemplos](../README.md)
