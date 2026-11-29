# Comparação de Extrações de Documentos

## 🎯 Objetivo do Módulo (Visão Geral)
O comando `lbds-comparar` (módulo `lbds.comparacao.pipeline`) é uma **ferramenta genérica e agnóstica** projetada para automatizar o desafio de avaliar se um modelo LLM previu os dados que deveriam ter sido previstos. Ele avalia e compara extrações brutas de textos não-estruturados para JSON estruturados produzidas por diversos "Modelos Candidatos" em oposição a um "Modelo Base" de referência (um gabarito humano ou um modelo professor), calculando um vasto array de métricas e consolidando os documentos em classes de dificuldade que darão insumos para gerar um Dataset de fine-tuning Curriculum Learning.

## 🚀 Funcionalidades Principais
- **Algoritmos de Ponta**: Suporta métricas clássicas de n-gram (ROUGE-1, ROUGE-2, ROUGE-L), similaridade semântica a nível de palavra baseada no transformer (BERTScore), similaridade semântica global de vetores sintéticos (Sentence-BERT), e distância exata via Levenshtein.
- **Aplicação Mapeada**: O YAML permite que você especifique exatamente em quais campos aplicará essas regras. Textos curtos e precisos vão com Levenshtein/ROUGE-2. Textos de resumos discursivos vão com BERTscore/SBERT. A agregação hierárquica lida muito bem com listas ordenadas.
- **Painéis Visuais Categóricos**: Analisa, gera subplanilhas de relatórios individuais por documento, exibe gráficos consolidando "Vitórias e Empates F1 Global F1 Estrutural" em agrupamentos visualmente ricos para pesquisadores avaliarem arquiteturas promissoras.
- **Divisão Baseada na Dificuldade**: Usando as pontuações compostas de taxa de F1 versus o volume descritivo original total detectado na Referência, a ferramenta gera matrizes e subdivide a população de documentos processados nas gavetas de "fácil/médio/difícil", distribuindo dados em proporções corretas de valid/teste/treino sob forte previsibilidade estratificada controlada pela SEED contínua.

## 🛠️ Como Executar (Início Rápido)
O script é agnóstico a comandos secundários e funciona via cardápio de entrada baseado nos seus arquivos YAML de experimento:

```bash
# Para rodar a análise completa (extração, comparação e relatórios) com um yaml específico:
lbds-comparar --config ./experimento_revisoes/meu_config_comparacao.yaml

# Para utilizar o console guiado (sem parâmetros informados):
lbds-comparar

# Para criar um YAML de exemplo comentado:
lbds-comparar --init meu_config_comparacao.yaml

# Para REGERAR apenas os gráficos, estatísticas, análise bayesiana ou a planilha base
# (sem refazer a análise pesada via NLP; exige que a análise principal já tenha rodado)
# (--estatisticas refaz a análise frequentista e a bayesiana)
lbds-comparar --config ./experimento_revisoes/meu_config_comparacao.yaml --graficos --estatisticas --planilha
```

## ⚙️ Configuração (O Arquivo YAML)
Todas as manobras e experimentos de comparação prescindem da necessidade de entrar no código. Você declara suas intenções dentro do arquivo `.yaml` de configuração, com as seguintes chaves de destaque:

- **`misc`**: Configurações diversas do projeto.
  - `pastas_base`: (Opcional) Permite definir uma lista de diretórios base (absolutos ou relativos) que atua como prefixo para resolver todos os caminhos dinamicamente. O sistema tentará validar as pastas na ordem informada. Exemplo:
    ```yaml
    misc:
      pastas_base: 
        - /servidor/projetos/meu-experimento     # caminho no servidor
        - /home/usuario/projetos/meu-experimento # caminho na máquina local
    ```
- **`saida`**: (Dicionário) `pasta` é a raiz dos relatórios, gráficos, planilhas e divisões de treino. `pasta_extracao` (obrigatória quando a entrada é `.parquet` ou `.csv`) é a pasta onde os JSONs extraídos das tabelas são gravados. `arquivo_base` dá o nome da planilha e do CSV, e `linguagem_graficos` (`pt` ou `en`, padrão `en`) define o idioma dos gráficos.
- **`modelo_base`**: Configurações do modelo de referência (gabarito). Pode usar `pasta` (diretório com JSONs) ou `arquivo` (`.parquet` ou `.csv`).
- **`modelos_comparacao`**: (Lista) Os modelos comparados com a referência. Cada modelo usa `pasta` ou `arquivo` (`.parquet` ou `.csv`), além de `rotulo`, `alias` opcional (nome curto nas figuras e no recorte de protocolos), `baseline: true` opcional (linha de referência nos gráficos de custo-eficiência), `pasta_treinamento` opcional (curvas de treino) e `ativo: false` para desabilitar o modelo.
- **`execucao.divisao`**: Define as frações destinadas à criação de splits (ex: `{treino: 0.7, teste: 0.2, validacao: 0.1}`). As proporções formam os CSVs em `/divisoes/`.
- **`configuracao_comparacao.campos_parquet`**: Mapeamento das colunas de tabelas quando o modelo ou base são `.parquet` ou `.csv`. É aqui que fica o mapeamento original (`resposta`, `id`) e regras do dataset bruto:
  - `saida_json`: (Opcional, Padrão `true`). Se definido como `false`, o pipeline assumirá que o conteúdo extraído da coluna (texto puro) deve ser encapsulado no formato `{"resposta": "texto puro"}` ao gerar os `.json` da base. Dessa forma, você lida corretamente com saídas de LLM que não são estruturadas nativamente.
- **`configuracao_comparacao.campos`**: A engrenagem primordial. Dicionário declarativo dizendo em quais chaves do JSON de predição você irá aplicar `bertscore`, `rouge_l`, `rouge_1`, `rouge_2`, `levenshtein` ou `sbert*`. Há dois campos especiais: `(global)` compara o JSON inteiro e `(estrutura)` compara a presença das chaves ("o modelo ao menos trouxe a estrutura do campo?"). Quando não aparecem em nenhuma lista, ambos são incluídos automaticamente: `(global)` com ROUGE-L e `(estrutura)` com ROUGE-1.
  - **Campos não mapeados:** além de `(global)` e `(estrutura)`, o comparador avalia **apenas** os campos listados. Campos do JSON que não aparecem em nenhuma métrica não são comparados individualmente.
- **`configuracao_comparacao.modelos`**: (Opcional) Permite sobrescrever os modelos SBERT e BERTScore padrão por modelos HuggingFace personalizados. Exemplo:
  ```yaml
  modelos:
    sbert:
      grande: "intfloat/multilingual-e5-base"  # override individual do SBERT grande
      grande_alias: "E5-Base"                  # apelido que será exibido nos relatórios e gráficos
      pequeno: "stjiris/bert-large-portuguese-cased-legal-mlm-mkd-nli-sts-v1"
      pequeno_alias: "STJIris"                 # se omitido, o alias usa o final do path ('...-sts-v1')
    bertscore: "microsoft/deberta-xlarge-mnli" # modelo personalizado para BERTScore
    bertscore_alias: "DeBERTa"
  ```
  Se omitido, o comparador usa os modelos e aliases padrão: SBERT pequeno (`MiniLM`), SBERT médio (`MPNet`), SBERT grande (`E5-Large`), e BERTScore (`mBERT`).
- **`configuracao_comparacao.campos_parquet`**: Mapeamento das colunas do arquivo `.parquet` para os dados esperados pelo pipeline (ver seção abaixo).
- **`configuracao_comparacao.filtro`**: Permite definir um arquivo CSV ou Parquet e a coluna que servirá como filtro para a extração e carga. Apenas os IDs (da coluna especificada) que coincidirem com os dados da tabela serão avaliados. Você também pode utilizar o parâmetro `dataset_filtro` para aplicar queries dinâmicas do Pandas sobre essa base antes da extração dos IDs.
  ```yaml
  filtro: 
    arquivo: "./dados/integras_experimento_summa_novos.parquet" # Suporta CSV ou Parquet
    campo_id: "seq_documento_acordao"
    dataset_filtro: "fold <= 10" # (Opcional) Query Pandas aplicada sobre o arquivo
  ```
- **`campos_virtuais`**: (Opcional) Dicionário que permite combinar o conteúdo de múltiplas chaves do JSON em um novo campo "virtual", gerado em tempo de execução durante a carga. Ideal para métricas globais (como SBERT) ou de Prompt (LLM-as-a-judge) que precisam avaliar grandes blocos de texto agregados.
  ```yaml
  campos_virtuais:
    Likert:
      - Materia
      - Temas.Ponto
      - Resumo
  ```
  **Nota:** Campos virtuais são omitidos dinamicamente nas métricas `(global)` e `(estrutura)` para evitar inflar contagens estruturais ou duplicar textos que já existam nas chaves originais.
- **`estatistica`**: (Opcional) Controla a estatística frequentista (`frequentista`, ligada por padrão) e a comparação bayesiana pareada entre protocolos (`bayesiana: true`) — ver as seções abaixo.

## 📐 Estatística Frequentista

Roda por padrão (desligue com `estatistica.frequentista: false`) e grava em `estatisticas/` um relatório por combinação de campo e métrica, com ranking descritivo, Friedman (com W de Kendall), Shapiro-Wilk das diferenças, Wilcoxon par a par com correção de Holm (*r* e *d* de Cohen), Nemenyi com diagrama de diferença crítica e grupos de equivalência.

Os alvos são `estatistica.metricas_automaticas.campos` × `metricas`. Sem essas listas, a análise usa o campo `(global)` de cada métrica em que ele estiver configurado. Os recortes de `estatistica.protocolos` (ver abaixo) valem também para a frequentista.

## 🎲 Comparação Bayesiana Pareada (Opcional)

Camada **complementar** à análise estatística frequentista (Friedman, Wilcoxon + Holm, Nemenyi), implementada em `lbds.comparacao.baycomp_runner` sobre `lbds.comparacao.bayesiana` (`baycomp.CorrelatedTTest`, Benavoli et al., 2017 — analítico, sem amostras nem semente).

O que ela acrescenta é o que o teste de hipótese nula não consegue expressar: a probabilidade posterior de **equivalência prática**. "Equivalente" vira achado, e não falha em rejeitar H₀; "inconclusivo" é desfecho legítimo.

### Ativação

```yaml
estatistica:
  frequentista: true
  bayesiana: true
  rope_likert: 0.1139              # transcrita do validacao.md do lbds-avaliar
  metricas_automaticas:
    rope: 0.0179                   # obrigatória (> 0) para as métricas automáticas
    campos: ["(global)"]
    metricas: [bertscore, sbert_medio]
```

Sem a chave `estatistica` (ou com `bayesiana: false`), a etapa bayesiana não roda.

### Os dois alvos

| Alvo | Fonte | O que mede |
|---|---|---|
| **Likert do juiz LLM** (principal) | `{protocolo}_nota` dos arquivos `.avaliacao.json` | qualidade percebida |
| **Métricas automáticas** (complementar) | colunas `{protocolo}_{campo}_{métrica}_F1` | fidelidade ao modelo base |

A matemática é exatamente a mesma para os dois alvos: `baycomp.CorrelatedTTest` medindo a probabilidade de a diferença média das distribuições estar contida na margem de irrelevância prática (a ROPE).

⚠️ As métricas automáticas comparam cada protocolo com o **modelo base**, portanto medem fidelidade de destilação, **não qualidade**: um protocolo que reproduz fielmente um erro do modelo base é premiado por elas. Entram como triangulação da Likert, nunca como veredito.

### Dados do juiz LLM

A seção principal consome os mesmos dados que a análise frequentista já usa — não há mecanismo novo. As notas vêm dos arquivos `{id}.avaliacao.json`, que chegam por um de dois caminhos convergentes:

- **entrada `.parquet`/`.csv`**: preencha `configuracao_comparacao.campos_parquet.avaliacao` com o nome da coluna que contém o JSON da avaliação (o padrão é `""`, ou seja, desligado);
- **entrada por pasta**: deixe os arquivos `{id}.avaliacao.json` junto dos `{id}.json`, seguindo `configuracao_comparacao.mascaras.avaliacao`.

O JSON da avaliação precisa ter ao menos a chave `nota` (Likert). `precision`/`recall`/`f1`, `explicacao` e `metricas_por_campo` são opcionais e alimentam as abas de avaliação LLM do Excel. Sem notas para ao menos dois protocolos, a seção principal é omitida com aviso registrado no próprio relatório.

### Parâmetros

Todas as chaves ficam dentro de `estatistica:`.

| Chave | Padrão | Efeito |
|---|---|---|
| `bayesiana` | `false` | ativa a etapa bayesiana |
| `frequentista` | `true` | ativa a etapa frequentista (Friedman, Nemenyi, Wilcoxon + Holm) |
| `limiar` | `0.95` | limiar único de classificação do heatmap e dos vereditos |
| `rope_likert` | — | **obrigatória** (> 0) para a Likert; margem sobre a diferença média das notas |
| `incluir_base` | `false` | inclui o modelo base na matriz da Likert (ignorado quando `protocolos` é usado) |
| `calibracao_rope` | `false` | marca a bateria como calibração entre réplicas: o modelo base fica de fora e é gerado `00_rope_sugerido.md` |
| `protocolos` | todos | recorte(s) **e ordem** dos protocolos; lista simples ou `{nome: [protocolos]}`, com `"TODOS"` para todos os modelos ativos e `"*"` para o professor virtual `★Prof` — ver abaixo |
| `metricas_automaticas.rope` | — | **obrigatória** (> 0) para as métricas automáticas; ROPE padrão dos campos |
| `metricas_automaticas.rope_por_campo` | — | ROPE própria por campo (ex.: `{Likert: 0.0153}`), sobrepõe a padrão |
| `metricas_automaticas.campos` | — | campos declarados em `configuracao_comparacao.campos` |
| `metricas_automaticas.metricas` | — | `bertscore`, `rouge_l`, `rouge_1`, `rouge_2`, `levenshtein`, `sbert_*` |

A sensibilidade à ROPE (ROPE/2, ROPE, 2·ROPE) é calculada automaticamente para cada campo.

**A ROPE é pré-registrada.** Este pipeline de protocolos não tem avaliadores humanos para calibrar a margem da Likert. Essa calibração é feita pelo `lbds-avaliar` (seção "Calibração da ROPE" do `validacao.md`), de onde o valor exato deve ser copiado para `rope_likert`. A transcrição manual força o pré-registro consciente. Para as métricas contínuas, rode antes uma bateria de réplicas com `calibracao_rope: true`: a ROPE sugerida sai em `00_rope_sugerido.md` e na coluna "ROPE Mín. (Eq)" do relatório (veja o exemplo [`exemplos/summa`](../exemplos/summa/README.md)).

Sem `rope_likert` (ou com valor ≤ 0), a seção da Likert é omitida com aviso no relatório. O mesmo vale para as métricas automáticas sem `metricas_automaticas.rope`.

### Saída

Subpasta `bayesiana/` na pasta de saída, limpa a cada execução:

```
bayesiana/
├── analise_bayesiana.md                     relatório consolidado (tabelas + leitura descritiva)
├── bayes_<recorte>_likert_juiz.csv          matriz de relações (formato longo)
├── bayes_<recorte>_likert_juiz_heatmap.png
├── bayes_<recorte>_<campo>_<metrica>.csv
├── bayes_<recorte>_<campo>_<metrica>_heatmap.png
├── bayes_<recorte>_<campo>_<metrica>_diferencas.png        gráfico de diferenças (média, IC 95%, ROPE)
└── bayes_<recorte>_<campo>_<metrica>_sensibilidade_rope.csv
```

`<recorte>` é o nome declarado em `protocolos`, em minúsculas e sem acentos (`Q1_ajuste_fino` → `q1_ajuste_fino`); o campo mantém o nome do YAML. Exemplo: `bayes_b_vs_d1_Likert_rouge_l_heatmap.png`. Sem recortes nomeados não há prefixo: `bayes_likert_juiz_heatmap.png`.

**Como ler o heatmap:** a cor comunica a categoria (verde = superior, azul = equivalente, vermelho = inferior, cinza = incerto), a intensidade comunica a magnitude da probabilidade posterior, e o número traz essa probabilidade explícita. `incerto` é categoria própria — ausência de evidência suficiente, não uma quarta relação. A diagonal é neutra porque `(Pi, Pi)` não é comparação.

**Limiar Único (0.95):** Este mesmo limiar classifica as células do heatmap e os vereditos. Todas as células têm suas probabilidades balizadas por esse valor de exigência forte.

### Recortes de protocolos

16 protocolos geram 120 pares, e o heatmap deixa de ser legível bem antes disso. A chave `protocolos` recorta a comparação sem tocar no resto do YAML, em duas formas.

**Lista simples** — um recorte único, arquivos sem prefixo:

```yaml
estatistica:
  bayesiana: true
  protocolos: ["A", "C", "D1", "D2"]   # alias ou rótulo, na ordem desejada
```

**Dicionário** — um recorte por questão de pesquisa, cada um com o seu conjunto de figuras, tabelas e seção no relatório:

```yaml
estatistica:
  bayesiana: true
  protocolos:
    Q1_ajuste_fino:    ["A", "B", "C"]
    Q3_escalonamento:  ["D1", "D2", "D3", "D4"]
    Q6_fusao:          ["B", "C", "D21", "D22", "D23"]
```

O nome vira **prefixo dos arquivos** (`bayes_q1_ajuste_fino_likert_juiz_heatmap.png`) e título da seção. É o caminho recomendado para o YAML de panorama: uma única comparação processada rende várias figuras focadas, cada uma com os protocolos que aquela questão de fato contrasta.

```bash
# ajustar as listas e reexecutar SÓ esta etapa — não refaz a comparação pesada
lbds-comparar --config meu_config.yaml --estatisticas
```

Cada recorte faz **duas** coisas:

- **recorte** — só os protocolos listados entram na matriz;
- **ordem** — linhas e colunas saem na sequência declarada. Isso importa porque os heatmaps da Likert e das métricas automáticas são lidos lado a lado: com as linhas em ordens diferentes, a comparação visual induz leitura errada.

Detalhes de comportamento:

- aceita o **alias** (o nome que aparece nas figuras e tabelas) ou o **rótulo** do YAML, sem diferenciar maiúsculas nem espaços em volta; em caso de colisão entre o alias de um modelo e o rótulo de outro, o rótulo vence;
- nomes que não casam com nenhum modelo viram **aviso explícito**, no console e no relatório — um erro de digitação não pode encolher o heatmap em silêncio;
- um recorte que resolva menos de dois protocolos é **pulado com um aviso**, sem interromper os demais;
- o mesmo protocolo pode aparecer em vários recortes — é o caso normal quando uma baseline serve de referência para mais de uma questão;
- o **modelo base** entra na Likert se você o listar (aí `incluir_base` é ignorado). Nas métricas automáticas ele não entra como modelo, porque as colunas medem similaridade *com* a base;
- nas métricas automáticas (frequentista e bayesiana), o **professor virtual `★Prof`** representa a concordância perfeita com a base: uma coluna com escore 1,0 em todos os documentos, que serve de teto de referência. Ele entra quando você lista `"*"` no recorte e, automaticamente, quando não há recorte ou o recorte é `"TODOS"`. Nunca entra com `calibracao_rope: true`, nem na Likert;
- o pareamento por documento é **por recorte**: um protocolo com escores faltando não derruba documentos dos recortes em que não aparece;
- os recortes ficam registrados no cabeçalho de `analise_bayesiana.md`, para que as figuras continuem interpretáveis meses depois.

Omitida a chave, entram todos os modelos ativos, na ordem do YAML (mais o `★Prof` nas métricas automáticas) — e o módulo avisa acima de 8 protocolos.

**Sobre o volume de saída:** o número de análises é `recortes × campos × métricas`, mais a Likert de cada recorte. Por exemplo, 6 recortes × 2 campos × 2 métricas geram 30 análises e cerca de 100 arquivos. Vale dimensionar `campos`/`metricas` de `metricas_automaticas` com isso em mente — elas são triangulação, e raramente valem todas as combinações.

## 📦 Suporte a Entrada via Parquet

### Visão Geral
O pipeline suporta dois modos de entrada para os modelos (base e comparação):

| Modo | Chave YAML | Descrição |
|---|---|---|
| **Tabela** | `arquivo:` | Arquivo `.parquet` ou `.csv` com uma linha por documento (formato da saída do `lbds-extrair`) |
| **Diretório** | `pasta:` | Diretório com um `{id}.json` por documento (e, opcionalmente, `{id}.tokens.json`, `{id}.avaliacao.json`) |

Quando a entrada é uma tabela, o pipeline automaticamente extrai os dados para um diretório de JSONs individuais antes de iniciar a comparação. A extração ocorre **uma única vez** e é cacheada — nas execuções seguintes, os dados já extraídos são reutilizados.

### Configuração de `campos_parquet`
Define o mapeamento entre as colunas do `.parquet` e os dados esperados:

```yaml
configuracao_comparacao:
  campos_parquet:
    id: "chave"             # (obrigatório) coluna com o ID do documento
    resposta: "resposta"    # (obrigatório) coluna com o JSON da extração → salvo como {id}.json
    resumo_tokens: "resumo" # (opcional) coluna com JSON de tokens → salvo como {id}.tokens.json
    avaliacao: ""           # (opcional) coluna com avaliação LLM → salvo como {id}.avaliacao.json
    erro: "erro"            # (opcional) coluna com mensagem de erro
```

### Pasta de Extração
A pasta onde os JSONs são extraídos é composta por:
```
<saida.pasta_extracao> / <nome_do_arquivo_sem_extensão> /
```
Exemplo: se `pasta_extracao: "./compara/"` e o arquivo é `saida_qwen7b.parquet`, os JSONs ficam em `./compara/saida_qwen7b/`.

### Mecanismo de Cache
Ao finalizar a extração, o sistema gera um arquivo `extracao_finalizada.md` na pasta de destino. Este arquivo funciona como um controle de cache:
- **Se existir:** a extração é pulada e o pipeline prossegue direto para a comparação.
- **Se removido:** uma nova extração é feita automaticamente na próxima execução.
- **Para forçar re-extração completa:** remova a pasta de destino inteira ou apenas o `extracao_finalizada.md`.

### Tratamento de Erros
- Registros com coluna `erro` preenchida no parquet são extraídos normalmente, mas com uma chave `"erro"` adicionada dentro do JSON gerado, permitindo que o fluxo existente os identifique e trate conforme a flag `ignorar_erro_extracao`.
- Registros com JSON inválido na coluna `resposta` geram um arquivo `{id}.json` com `{"erro": "JSON inválido na resposta: ..."}`, mantendo rastreabilidade completa.

## 🔄 Replicando Experimentos e Usando em Treino
- Os **Relatórios Analíticos**, CSVs globais e Gráficos residirão perenemente na infraestrutura em `<saida.pasta>/`.
- **Insumo para Treino**: A pasta `<saida.pasta>/divisoes` traz um `divisao_<base>_<modelo>.csv` (e `.xlsx`) por modelo, com o `id` de cada documento, as métricas por campo, a contagem de chaves e de tokens, a `dificuldade` (`facil`, `medio`, `dificil`), uma nota de dificuldade de 1 a 10 (`dificuldade_int`) e a fração sorteada em `alvo` (`treino`, `teste` ou `validacao`).
- No projeto [`llms`](https://github.com/luizanisio/llms), esse CSV é indicado em `curriculum.divisao[x].arquivo` do YAML de treinamento (`treinar_unsloth.py`) para o fine-tuning com curriculum learning.

## 📊 Exemplo de saída (Summa)

![Desempenho médio por campo (ROUGE F1) — exemplo Summa](imagens/summa_comparativo_campos_rouge.png)

![Heatmap bayesiano pareado (ROUGE-L no campo Likert) — exemplo Summa](imagens/summa_bayes_b_vs_d1_likert_heatmap.png)

Os dois gráficos acima vêm da execução de [`exemplos/summa/02_comparar_b_d1.yaml`](../exemplos/summa/02_comparar_b_d1.yaml) (recorte ilustrativo de 20 acórdãos anonimizados, comparando o protocolo `B` com três réplicas de treino do protocolo `D1`). O primeiro permite inspecionar rapidamente onde cada modelo ganha ou perde **campo a campo** — incluindo os campos virtuais `Likert` e `MetaDados` — mostrando, por exemplo, vantagem do `Qwen7B(b)` em `Dispositivo`, `Resumo` e `Likert`, enquanto campos como `MetaDados` e `Temas.Doutrina` variam pouco entre os modelos. O segundo transforma essa diferença observada no campo `Likert` em decisão estatística pareada (com `ROPE = 0,0153` e limiar de 95%): as células verdes e vermelhas confirmam que `B` supera `D1` (99,0%) e `D1a` (95,8%), enquanto as células cinzas (`B × D1b` e os pares entre as réplicas `D1`, `D1a` e `D1b`) sinalizam casos **incertos**, em que a amostra pequena ainda não basta para cravar superioridade nem equivalência prática.
