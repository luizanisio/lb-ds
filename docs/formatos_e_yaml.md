# Formatos de dados e configuração YAML

Este documento descreve o que cada ferramenta lê e grava. Esse formato é a interface
pública do pacote: YAMLs e arquivos que seguem estas regras funcionam entre versões
compatíveis. Para todas as opções, gere um YAML comentado com `lbds-extrair --init` ou
`lbds-comparar --init` (`--formato pasta` para entradas em pastas de JSON).

## Regras comuns

- **Caminhos relativos** partem da pasta do YAML.
- **`misc.pastas_base`** (lista): a primeira pasta que
  existir vira a base dos caminhos relativos, o que permite que um mesmo YAML rode em várias
  máquinas. Se a lista for declarada e nenhuma pasta existir, a pasta do YAML é usada e um aviso
  lista os caminhos tentados.
- **`misc.pastas_modelos`**: pastas onde procurar modelos locais (vLLM) e adaptadores LoRA.
- **`.env`** (chaves de API, `HF_HOME` etc.): o primeiro encontrado entre `--env ARQUIVO`,
  `LBDS_ENV_FILE`, busca ascendente a partir da pasta do YAML, busca ascendente a partir do
  diretório atual e `~/.config/lbds/.env`. Os valores do `.env` **sobrescrevem** variáveis já exportadas.
  Modelo: [`.env.example`](../.env.example).
- Todo relatório registra a versão do lb-ds usada (`lbds_versao` no resumo da extração,
  `execucao.log` da comparação, seção *Reprodutibilidade* da avaliação).

## `lbds-extrair` — extração em lote

**Entrada** (`entrada:`):

| Chave | Descrição |
|---|---|
| `arquivo` | `.parquet`/`.csv` ou uma pasta de `.txt` (nome do arquivo = chave) |
| `campo_chave`, `campo_texto` | colunas com o id e o texto (parquet/csv) |
| `prompt_template`, `variavel_texto` | arquivo de template e o marcador substituído pelo texto |
| `system_prompt` | opcional; com modelo local, aplica o chat template do modelo |
| `filtro` | opcional: subconjunto de ids (CSV externo e/ou `dataset_filtro`) |

**Modelo** (`modelo.caminho`): prefixo de API remota — `or:` OpenRouter, `tg:` Together (extra
`[apis-extras]`), `mt:` Maritaca, `vl:` servidor vLLM/compatível com OpenAI (`VLLM_URL`), `oa:` serviço
OpenAIA (`OA_KEY`) — ou um modelo HuggingFace local (vLLM, extra `[vllm]`). `modelo.lora` é opcional.

**Saída** (`saida.arquivo`): `.parquet` com uma linha por item, ou uma pasta com `{chave}.txt`
e `{chave}.json`.

| Coluna | Conteúdo |
|---|---|
| `chave` | id do item |
| `resposta` | texto gerado (`tipo_saida: str`) ou JSON validado/corrigido (`tipo_saida: json`) |
| `resumo` | JSON com `prompt_tokens`, `completion_tokens`, `total_tokens`, `finish_reason`, `model`, `tempo` |
| `erro` | mensagem de erro (vazia quando deu certo) |

A execução é **retomável**: itens já gravados com sucesso não são reenviados. Ao terminar,
grava `<saida>_resumo.json`, `<saida>_predicoes.csv` e boxplots de tokens e tempo.
O código de saída `3` indica que a API recusou por falta de crédito, e os itens recusados
continuam pendentes.

## `lbds-comparar` — comparação multi-métrica

**Fontes**: `modelo_base` (gabarito/referência) e `modelos_comparacao` (lista). Cada uma tem
`arquivo:` (`.parquet`/`.csv`) ou `pasta:` (pasta de JSONs), além de `rotulo`, `alias`
opcional, `ativo`, `baseline` opcional (linha de referência nos gráficos de custo-eficiência) e
`pasta_treinamento` opcional (curvas de treino).

**Tabelas** (`configuracao_comparacao.campos_parquet`, que pode ser sobrescrito por fonte):

| Chave | Descrição |
|---|---|
| `id` | coluna com o id do documento |
| `resposta` | coluna com a extração |
| `saida_json` | `true` = a resposta é um JSON; `false` = texto livre, encapsulado como `{"resposta": "<texto>"}` |
| `resumo_tokens`, `erro`, `avaliacao` | colunas opcionais (tokens, erro, avaliação de juiz) |

As tabelas são extraídas para `saida.pasta_extracao`, um JSON por documento. Declare `configuracao_comparacao.mascaras` (`extracao: ".json"` etc.), como nos
exemplos: o padrão sem máscaras espera ids numéricos de 12 dígitos.

**Métricas por campo** (`configuracao_comparacao.campos`):

| Chave | Métrica | Extra |
|---|---|---|
| `rouge_l`, `rouge_1`, `rouge_2` | ROUGE (F1, P, R) | — |
| `levenshtein` | similaridade de edição | — |
| `bertscore` | BERTScore (modelo configurável em `modelos.bertscore`) | `[bert]` |
| `sbert`, `sbert_pequeno`, `sbert_medio`, `sbert_grande` | similaridade de embeddings | `[bert]` |

Os nomes de campo são as chaves do JSON. `(global)` é o documento inteiro e `(estrutura)` é a
presença das chaves. Campos vazios nos dois lados contam como acerto; veja
[`regras_campos_vazios.md`](regras_campos_vazios.md).

**Estatística** (`estatistica:`): `frequentista` (Friedman, Nemenyi/CD, Wilcoxon + Holm; ligada
por padrão) e `bayesiana` (baycomp, ROPE, sensibilidade), com recortes em `protocolos`, a ROPE da
Likert em `rope_likert` e as métricas em `metricas_automaticas` (`rope` obrigatória > 0). Veja [`comparar_extracoes.md`](comparar_extracoes.md).

**Saída** (`saida.pasta`): `<arquivo_base>.xlsx` e `.csv` (uma linha por documento, uma coluna
por modelo × campo × métrica), `estatisticas/`, `bayesiana/`, `graficos/`, `divisoes/` (divisões de
treino/validação/teste por dificuldade), `jsons/`, `execucao.log` e `uso_memoria.csv`.

## `lbds-avaliar` — validação Likert (juiz LLM × humanos)

**Entrada**: uma pasta por avaliador com `saida_juiz_llm.parquet`. As pastas de um grupo têm
sufixo numérico (`gpt5_01/`, `gpt5_02/`, … ou `humanos01/`, …) e o tipo de cada grupo vai no
comando: `--grupos gpt5:llm humanos:humano`.

| Coluna | Conteúdo |
|---|---|
| `chave` | `<id_documento>_<fonte>`; o id **não pode conter `_`** |
| `resposta` | JSON `{"nota": 1..4, "problemas": ["alucinacao", ...]}` |
| `resumo`, `erro` | como na saída do `lbds-extrair` |

Problemas reconhecidos: `alucinacao`, `omissao`, `erro_factual`, `atribuicao_errada`,
`nao_consta_indev`. É o mesmo formato que o `lbds-extrair` grava com `tipo_saida: json`, de
modo que a saída de um juiz LLM entra direto. Avaliações humanas precisam ser convertidas
para este formato antes.

**Saída** (`--saida`): `validacao.md` (gate com três desfechos: VALIDADO, VALIDADO COM RESSALVA e
NÃO VALIDADO), `tabela_concordancia.csv` (κw, IC, viés), `tabela_decisao_binaria.csv`,
`tabela_calibracao_rope.csv`, `tabela_controle_negativo.csv`, `notas_medianas_pareadas.csv`, uma
pasta por grupo e as figuras.
Veja [`realizar_avaliacoes.md`](realizar_avaliacoes.md).
