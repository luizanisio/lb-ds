# Heatmap de comparação bayesiana

Guia de leitura e uso da figura produzida por `heatmap`, em `lbds.comparacao.bayesiana`,
e do gráfico companheiro `grafico_diferencas` ("Medindo as diferenças").

A figura resume, numa única matriz, a comparação pareada de todos os pares de um
conjunto de protocolos (ou avaliadores, ou fontes). Cada célula responde a uma
pergunta sobre **um par**. A matriz inteira mostra o **padrão**: quem supera
vários, quem é predominantemente equivalente e onde a evidência não fecha.

Onde é usada:

| Contexto | Entrada | Quem chama |
|---|---|---|
| Validação do juiz LLM | notas medianas por avaliador/fonte | `lbds-avaliar --bayes` (`lbds.avaliacao.graficos`) |
| Comparação entre protocolos | Likert do juiz e métricas automáticas | `lbds-comparar`, com `estatistica.bayesiana: true` (`lbds.comparacao.baycomp_runner`) |

---

## 1. O que a figura afirma e o que não afirma

Cada célula `(linha, coluna)` carrega três probabilidades posteriores, que somam
1, sobre a relação **da linha em relação à coluna**:

| coluna na matriz | significado na figura |
|---|---|
| `p_esquerda` | **superior**: a linha supera a coluna |
| `p_rope` | **equivalente**: a diferença média cai dentro da ROPE |
| `p_direita` | **inferior**: a linha é superada pela coluna |

A convenção é sempre **maior é melhor**. Se o escore comparado for um erro (ou
qualquer métrica em que menor seja melhor), inverta os argumentos ao construir a
comparação, porque a figura não tem como detectar isso. Quando "maior" não
significa "melhor" (ex.: taxa de aprovação), `rotulos_categorias` troca só o texto da
legenda.

**A figura não produz ranking.** Como as relações podem ser intransitivas,
ordenar os protocolos por número de vitórias criaria uma ordem que os dados não
sustentam. A tabela `sintese` conta as relações por protocolo justamente para
localizar padrões *sem* transformá-los em posição, e informa em `attrs["ciclos"]`
se as relações de superioridade formam ciclos.

**A figura não é um teste de hipótese.** Não há p-valor nem H₀ rejeitada. O que se
lê é probabilidade posterior: dados os documentos observados, qual a probabilidade
de esta relação valer. Por isso `equivalente` é um achado positivo, e não uma falha
em detectar diferença.

---

## 2. Anatomia da figura

```
                Comparação bayesiana entre protocolos — Likert             ← título (opcional)
     baycomp.CorrelatedTTest · ROPE = 0,1051 · n = 471 · limiar = 0,95     ← subtítulo (parâmetros)

              A         B         C        D1
     A        —       99,9%     97,2%    100,0%     ← linha: relação de A
     B      99,9%       —       88,4%     99,1%
     C      97,2%     88,4%       —       99,6%
    D1     100,0%     99,1%     99,6%       —

     ■ superior   ■ equivalente   ■ inferior   ■ incerto (< 0,95)
```

| elemento | o que comunica |
|---|---|
| **cor** | a **categoria** da relação (ver §3) |
| **intensidade** | a **magnitude** da probabilidade que decidiu a célula |
| **número** | a mesma probabilidade, explícita, em percentual |
| **diagonal** | cinza-claro com `—`, porque `(Pi, Pi)` não é comparação |
| **subtítulo** | o teste, a ROPE, o `n` pareado e o limiar |
| **legenda** | os quatro estados, com o limiar declarado |

### As cores

| estado | cor | código |
|---|---|---|
| superior | verde | `#2e7d4f` |
| equivalente | azul | `#2c6e91` |
| inferior | vermelho | `#b23a48` |
| incerto | cinza | `#8a8a8a` |

### A escala de intensidade

A saturação **não** começa em zero: começa em 1/3, a probabilidade de uma
relação sorteada ao acaso entre as três. Sem isso, toda a faixa onde a leitura
de fato acontece (0,74 a 0,95) sairia visualmente quase idêntica.

As células `incerto` recebem uma escala deliberadamente mais lavada (no máximo
~45% de saturação, contra 100% das demais). É uma decisão de projeto: incerteza
não deve competir visualmente com as relações que a evidência sustenta.

### A cor do texto

Em células classificadas, o número fica branco sobre fundo escuro e escuro sobre
fundo claro.

Em células **`incerto`**, o número aparece em negrito e com a cor da relação
*dominante* (função `dominante`): verde se `p_esquerda` lidera, vermelho se
`p_direita`, azul se `p_rope`. É uma informação que o fundo cinza descarta: a célula
não alcançou o limiar, mas a evidência ainda aponta para algum lado. Sem isso, duas
células cinzas de naturezas opostas (uma quase equivalente, outra quase superior)
ficariam visualmente idênticas.

### O subtítulo

Sem ele, os números da figura não se interpretam:

- **o teste** (`baycomp.CorrelatedTTest`, o único usado no pacote);
- **a ROPE**, que define a faixa central de equivalência (§4);
- **`n`**, o número de pares, que governa a saturação das probabilidades (§6);
- **o limiar**, o corte que separou `incerto` do resto.

---

## 3. Como uma célula é classificada

```
classificação = a categoria com a maior das três probabilidades,
                se ela for >= limiar
              caso contrário: incerto
```

O limiar padrão é **0,95** (`LIMIAR_PADRAO`), o mesmo valor usado no gate de
validação do juiz e no gráfico de diferenças. Benavoli et al. (2017, §3.2) o adotam
para decisões automáticas.

`incerto` é **categoria própria**, não uma quarta relação: significa ausência de
evidência suficiente, e não a existência de algo intermediário entre superior,
equivalente e inferior. O número impresso continua sendo a maior probabilidade e
informa quão perto do limiar a evidência chegou.

---

## 4. O teste e a ROPE

Toda a análise do pacote, tanto para Likert quanto para métricas contínuas, usa o
**`baycomp.CorrelatedTTest`** (Benavoli et al., 2017, JMLR 18:1-36), proposto para
comparar dois algoritmos em **um único conjunto de dados com observações pareadas**.
O cálculo é analítico (posterior de Student, com a correção de Nadeau-Bengio para a
variância): é determinístico, sem amostragem Monte Carlo e sem semente a registrar.

O teste calcula a probabilidade de a **diferença média** dos escores pareados cair
dentro de uma Região de Equivalência Prática (ROPE). A ROPE é obrigatória e > 0,
porque com `rope = 0` o baycomp não devolve a probabilidade de equivalência.

- **Likert (validação do juiz)**: a ROPE é calibrada pela divergência entre os
  especialistas humanos (`lbds.avaliacao.pipeline.calibrar_rope`), na mesma unidade
  das notas.
- **Métricas contínuas (BERTScore, ROUGE, SBERT…)**: a ROPE atua sobre os escores
  brutos e precisa ser pré-registrada (`metricas_automaticas.rope` no YAML).

A ROPE determina o resultado. Com escores comprimidos (caso típico de BERTScore e
SBERT), uma ROPE pequena demais esvazia a zona central e satura a figura em
verde/vermelho; uma grande demais engole tudo e deixa a figura azul. A transição
entre os extremos é rápida. Por isso o `lbds-comparar` grava uma varredura de
sensibilidade (`*_sensibilidade_rope.csv`, valores em
`metricas_automaticas.rope_sensibilidade`), e a matriz traz, para cada par, a
`rope_minima`: a menor ROPE sob a qual o par seria classificado como equivalente.

---

## 5. Simetria: por construção, não por coincidência

Cada par **não ordenado** é calculado uma única vez. A célula espelhada é
*derivada* trocando `p_esquerda` por `p_direita` e invertendo o sinal da diferença
média e do intervalo de credibilidade.

Consequências práticas:

- `P(Pi > Pj)` e `P(Pj < Pi)` são **o mesmo número**, não duas estimativas que por
  acaso coincidem;
- **a simetria da figura não serve como verificação de consistência dos dados.**
  Ela é garantida pela construção e apareceria mesmo se a entrada estivesse
  errada. Para verificar os números, use as contagens ordinais (`x_melhor`,
  `empate`, `y_melhor`) e a diferença média com IC 95%, presentes na matriz.

---

## 6. Roteiro de leitura

1. **Leia o subtítulo primeiro**: teste, ROPE, `n` e limiar.
2. **Varra por linhas.** Uma linha predominantemente verde indica um protocolo
   que supera vários outros; predominantemente azul, um que é praticamente
   equivalente a vários.
3. **Localize o cinza.** São as comparações em que a evidência não fechou, um
   desfecho legítimo, a ser reportado como tal.
4. **Olhe os números, não só as cores.** Duas células verdes com 95,1% e 99,9%
   dizem coisas bem diferentes.
5. **Vá ao gráfico de diferenças e à matriz** para o que a figura não mostra:
   diferença média com IC 95%, contagens de documentos e ROPE mínima.

### Armadilhas

**As probabilidades saturam com `n` grande.** Com milhares de documentos, a
posterior fica tão estreita que a probabilidade da direção vai a 1 mesmo para
diferenças triviais. Uma matriz inteira de "100,0%" não significa que todos os
protocolos sejam muito diferentes entre si. Significa que há dados suficientes
para ter certeza da direção, qualquer que seja a magnitude. **O conteúdo
científico, nesse caso, está nas contagens e na diferença média com intervalo**,
não na probabilidade.

**Direção confiável e magnitude trivial coexistem.** Um par pode ter a direção
bem estabelecida (IC inteiramente de um lado do zero) e, ainda assim, diferença
média dentro da ROPE. Não é contradição: é exatamente a situação que o teste de
hipótese nula não consegue expressar, e a razão de reportar as duas quantidades.

**Limiar único (0,95).** O heatmap classifica a 0,95, o mesmo valor de exigência
cobrado na validação do juiz e no gráfico de diferenças.

**Métricas de similaridade com um modelo de referência medem fidelidade, não
qualidade.** Quando a comparação é contra um professor/gabarito, um protocolo que
reproduz fielmente um erro do professor é premiado. Essas figuras entram como
triangulação, nunca como veredito.

**Nunca escolha a margem depois de ver a figura.** As varreduras de sensibilidade
existem para demonstrar que a conclusão **não** depende de um número escolhido a
dedo. Lê-las e então adotar o valor que produz o resultado desejado é escolher a
conclusão e inventar o critério depois: é a versão bayesiana do *p-hacking*, e
detectável.

---

## 7. Como gerar

```python
from lbds.comparacao.bayesiana import matriz_pares, heatmap, grafico_diferencas, sintese

# notas: DataFrame com uma coluna por protocolo e linhas pareadas (mesmo documento)
matriz = matriz_pares(notas, rope=0.1051, nomes=["A", "B", "C", "D1"])  # limiar=0.95

heatmap(matriz, arquivo_saida="bayes_likert_heatmap.png",
        titulo="Comparação bayesiana entre protocolos — Likert")
grafico_diferencas(matriz, arquivo_saida="bayes_likert_diferencas.png")
tabela = sintese(matriz)          # contagem de relações por protocolo
tabela.attrs["ciclos"]            # [] = relações de superioridade sem ciclos
```

Para um único par, use `Comparacao(x, y, rope=...)`. Ela expõe `probabilidades`,
`classificacao`, `ic95`, `contagens` e `rope_minima_equivalencia()`.

### Parâmetros que mudam a leitura da figura

| função | parâmetro | efeito |
|---|---|---|
| `matriz_pares` | `nomes` | recorte e **ordem** das linhas/colunas |
| `matriz_pares` | `rope`, `limiar` | margem de equivalência e corte de `incerto` (padrão 0,95) |
| `heatmap` | `titulo`, `rotulo` | título e entidade (`"protocolo"`, `"avaliador"`, `"fonte"`) |
| `heatmap` | `casas`, `dpi`, `figsize` | decimais do percentual, resolução e tamanho (calculado pelo nº de protocolos) |
| `heatmap`, `grafico_diferencas` | `rotulos_categorias` | texto da legenda quando "maior" não é "melhor" |
| `grafico_diferencas` | `rotulo_escala`, `sentido_positivo` | texto do eixo x |

> **Trave a ordem com `nomes` sempre que for gerar mais de uma matriz.** Os
> heatmaps de métricas diferentes são feitos para serem lidos lado a lado; com as
> linhas em ordens diferentes, a comparação visual induz leitura errada. No
> `lbds-comparar`, isso é garantido pela chave `estatistica.protocolos` do YAML, que
> define recorte **e** ordem.

O gráfico de diferenças é legível até cerca de 6 protocolos (15 pares). Acima disso,
use o heatmap.

---

## 8. O que a matriz traz além da figura

`matriz_pares` devolve um DataFrame em **formato longo**, uma linha por par
*ordenado*. A figura usa só algumas dessas colunas; as demais sustentam a discussão
no texto.

| coluna | conteúdo |
|---|---|
| `linha`, `coluna` | os dois protocolos do par (relação da linha em relação à coluna) |
| `p_esquerda`, `p_rope`, `p_direita` | as três probabilidades (superior, equivalente, inferior) |
| `classificacao`, `probabilidade` | o que a figura desenha |
| `diferenca_media`, `ic_inf`, `ic_sup` | diferença média (linha − coluna) e IC 95% de credibilidade |
| `variancia`, `gl` | variância (com Nadeau-Bengio) e graus de liberdade da posterior |
| `x_melhor`, `empate`, `y_melhor` | contagens ordinais puras: documentos em que a linha ganha, empata e perde |
| `media_linha`, `media_coluna` | média de cada protocolo |
| `rope_minima` | menor ROPE sob a qual o par seria classificado como equivalente ao limiar |
| `n`, `rope` | tamanho da amostra pareada e ROPE usada |

Os parâmetros globais ficam em `matriz.attrs` (`nomes`, `rope`, `limiar`, `teste`,
`n`) e são lidos pelo heatmap. **O pandas descarta `attrs` em várias operações**:
quem filtrar ou serializar a matriz precisa recopiá-los, senão a figura perde o
subtítulo e a ordem.

---

## 9. Figuras e tabelas companheiras

| ferramenta | responde |
|---|---|
| `grafico_diferencas` | quanto separa cada par (diferença média, IC 95%, faixa da ROPE e P(equivalência)) |
| `sintese` | quantas vezes cada protocolo é superior/equivalente/inferior/incerto, sem ordenar |
| `verificar_transitividade` | se as relações de superioridade formam ciclos |
| `Comparacao.rope_minima_equivalencia` | a fronteira exata (brentq) da equivalência para um par |
| `lbds.avaliacao.pipeline.calibrar_rope` | a ROPE das notas Likert, calibrada pela divergência entre especialistas |
| `*_sensibilidade_rope.csv` (`lbds-comparar`) | como as classificações mudam ao variar a ROPE |

---

## 10. O que declarar ao reportar

- o **método**: `baycomp.CorrelatedTTest` (Benavoli et al., 2017, JMLR 18:1-36),
  analítico e determinístico (posterior de Student);
- a **margem (ROPE)**, com a origem do valor: calibrada empiricamente pelo controle
  negativo humano ou pré-registrada;
- o **limiar único** de classificação e dos vereditos (0,95);
- as **análises de sensibilidade** (varredura da ROPE e `rope_minima`);
- os pares em que a amostra é tão grande que as probabilidades saturam, com a
  interpretação feita pelas contagens ordinais e pela diferença média com IC.

---

## Nota de implementação: por que matplotlib

Os requisitos originais desta figura apontavam para Plotly, pela interatividade e
pelo *hover* com as três probabilidades completas. A implementação usa
**matplotlib**, por três razões que continuam valendo:

1. o destino das figuras é **PNG embutido em relatórios Markdown e na
   dissertação**, um artefato estático, versionável e imprimível;
2. o *hover* seria o único lugar das três probabilidades completas, e elas
   precisam existir num artefato citável: ficam na matriz em CSV, ao lado da
   figura, junto com as contagens e a diferença média com intervalo;
3. o pipeline já gera todas as demais figuras em matplotlib, e uma segunda
   dependência gráfica não se pagaria.

A exigência de fundo, uma figura **categórica *e* quantitativa ao mesmo tempo** e
não um gradiente contínuo de escala única, foi mantida integralmente:

```
categoria    → cor
probabilidade → intensidade + valor numérico
incerteza    → categoria explícita, visualmente contida
```
