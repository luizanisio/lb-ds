# -*- coding: utf-8 -*-
"""Testes unitários CPU-only dos módulos de treinamento (config, dataset, pipeline, fusão,
histórico, Ollama e gráficos), sobre um mini-experimento sintético no formato do puil-mini."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from lbds.treinamento import fusao as fz
from lbds.treinamento.pipeline import CurriculumTracker, arredondar_seq_length

DADOS = Path(__file__).resolve().parent / "dados_treinamento"
IDS = [f"x_{i:03d}" for i in range(1, 21)]
ALVOS = ["treino"] * 14 + ["validacao"] * 3 + ["teste"] * 3
# validação e teste espalhados entre as duas faixas de ID usadas pelas etapas
ALVO_POR_ID = dict(zip(["x_001", "x_002", "x_003", "x_004", "x_005", "x_006", "x_007",
                        "x_011", "x_012", "x_013", "x_014", "x_015", "x_016", "x_017",
                        "x_008", "x_018", "x_019", "x_009", "x_010", "x_020"], ALVOS))

_BLOQUEIO = (
    "import sys, importlib.abc\n"
    "class _Bloqueia(importlib.abc.MetaPathFinder):\n"
    "    def find_spec(self, nome, path=None, target=None):\n"
    "        if nome.split('.')[0] in {'torch', 'transformers', 'trl', 'peft', 'datasets', 'bitsandbytes', 'vllm'}:\n"
    "            raise ModuleNotFoundError(f'No module named {nome!r}', name=nome)\n"
    "        return None\n"
    "sys.meta_path.insert(0, _Bloqueia())\n"
)


def _rodar_sem_stack(*args, cwd):
    codigo = _BLOQUEIO + (
        "import runpy\n"
        f"sys.argv = ['lbds', *{list(args)!r}]\n"
        "runpy.run_module('lbds', run_name='__main__')\n"
    )
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    env.pop("LBDS_ENV_FILE", None)
    return subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True,
                          timeout=300, cwd=cwd, env=env)


@pytest.fixture
def experimento(tmp_path):
    """Mini-experimento: 20 perguntas, divisão 14/3/3 e um YAML com duas etapas filtradas por ID."""
    (tmp_path / "dados").mkdir()
    (tmp_path / "divisoes").mkdir()
    pd.DataFrame({"id": IDS, "prompt": [f"Pergunta {i}?" for i in IDS]}).to_csv(
        tmp_path / "dados" / "entrada.csv", index=False)
    pd.DataFrame({"id": IDS, "completion": [f"Resposta {i}." for i in IDS]}).to_csv(
        tmp_path / "dados" / "saida.csv", index=False)
    (tmp_path / "dados" / "prompt.txt").write_text("Responda: <<--TEXTO-->>", encoding="utf-8")
    pd.DataFrame({"id": IDS, "alvo": [ALVO_POR_ID[i] for i in IDS]}).to_csv(
        tmp_path / "divisoes" / "divisao.csv", index=False)
    cfg = {
        "misc": {"pastas_base": [str(tmp_path)], "pastas_modelos": [str(tmp_path / "modelos")]},
        "curriculum": {
            "saida": {"dataframe": "dados/saida.csv", "dataframe_col": "completion",
                      "dataframe_id": "id", "formato": "texto", "texto_criptografado": False},
            "entrada": {"dataframe": "dados/entrada.csv", "dataframe_col": "prompt", "dataframe_id": "id",
                        "prompt_template": "dados/prompt.txt", "tag_texto": "<<--TEXTO-->>",
                        "texto_criptografado": False, "prompt_criptografado": False},
            "validacao": {"exigir_json_valido": False, "exigir_ids_pareados": False},
            "divisao": [
                {"arquivo": "divisoes/divisao.csv", "alias": "inicio",
                 "dataset_filtro": "id_arquivo <= 'x_010'", "tipo": "lora", "pace_epochs": 1},
                {"arquivo": "divisoes/divisao.csv", "alias": "fim",
                 "dataset_filtro": "id_arquivo > 'x_010'", "tipo": "lora", "pace_epochs": 2},
            ],
        },
        "modelo": {"base_model_name": "Qwen2.5-0.5B-Instruct", "saida": "treinos/Qwen2.5-0.5B-Instruct(t1)"},
        "treinamento": {"eval_steps": "20%", "batch_size": 2, "grad_batch_size": 8, "num_train_epochs": 1,
                        "max_seq_length": 256, "learning_rate": 2e-5, "nbits": 4,
                        "train_on_responses_only": True},
    }
    caminho = tmp_path / "04_treinar_t1.yaml"
    caminho.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return caminho


# ---------------------------------------------------------------------------
# config + dataset
# ---------------------------------------------------------------------------

def test_yaml_monta_etapas_com_filtro(experimento):
    from lbds.treinamento.config import YamlTreinamento
    cfg = YamlTreinamento(str(experimento))
    etapas = cfg.curriculum_treino
    assert [e.alias for e in etapas] == ["inicio", "fim"]
    assert [e.pace_epochs for e in etapas] == [1, 2]
    assert etapas[0].dataset_filtro == "id_arquivo <= 'x_010'"
    assert cfg.modelo.saida.endswith("Qwen2.5-0.5B-Instruct(t1)")


def test_divisao_completa_e_eval_global(experimento):
    from lbds.treinamento.config import YamlTreinamento
    cfg = YamlTreinamento(str(experimento))
    divisao = cfg.dataset_manager.carregar_divisao_completa(cfg.curriculum)
    assert len(divisao) == 20
    assert {info["alvo"] for info in divisao.values()} == {"treino", "validacao", "teste"}
    assert divisao["x_001"]["etapas"] == 2
    assert "inicio" in divisao["x_001"]["divisoes"] and "fim" in divisao["x_015"]["divisoes"]
    eg = cfg.dataset_manager.verificar_eval_global_necessario(cfg.curriculum_treino)
    # as etapas validam IDs diferentes (x_008 × x_018, x_019), então o eval_global é necessário
    assert eg["necessario"] is True
    assert eg["ids_global"] == {"x_008", "x_018", "x_019"}


def test_mensagens_aplicam_template_e_resposta(experimento):
    from lbds.treinamento.config import YamlTreinamento
    cfg = YamlTreinamento(str(experimento))
    divisao = cfg.dataset_manager.carregar_divisao_completa(cfg.curriculum)
    msgs = cfg.dataset_manager.carregar_mensagens_de_pastas(alvo="teste", divisao=divisao)
    assert len(msgs) == 3
    texto = json.dumps(msgs, ensure_ascii=False)
    assert "Responda: Pergunta x_009?" in texto and "Resposta x_009." in texto


def test_datasets_dry_run_sem_stack(experimento):
    r = _rodar_sem_stack("treinar", str(experimento), "--datasets", cwd=experimento.parent)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    relatorio = experimento.parent / "treinos" / "Qwen2.5-0.5B-Instruct(t1)" / "treinamento" / "relatorio_datasets.md"
    texto = relatorio.read_text(encoding="utf-8")
    assert "inicio" in texto and "fim" in texto


def test_graficos_sem_stack(experimento):
    pasta = experimento.parent / "treinos" / "Qwen2.5-0.5B-Instruct(t1)" / "treinamento"
    pasta.mkdir(parents=True)
    shutil.copy(DADOS / "training_metrics.jsonl", pasta)
    r = _rodar_sem_stack("treinar", str(experimento), "--graficos", cwd=experimento.parent)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    assert (pasta / "treinamento_loss.png").stat().st_size > 0
    assert (pasta / "relatorio_estatistico.md").is_file()


def test_carregar_training_metrics():
    from lbds.treinamento.graficos import GraficoTreinamento
    m = GraficoTreinamento.carregar_training_metrics(str(DADOS))
    assert m["train_data"] and m["eval_data"]
    assert all("eval_loss" in e for e in m["eval_data"])
    assert GraficoTreinamento.carregar_training_metrics(str(DADOS / "nao_existe")) is None


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tokens,esperado", [(3900, 4352), (3840, 4096), (256, 512), (1, 512), (0, 256)])
def test_arredondar_seq_length(tokens, esperado):
    assert arredondar_seq_length(tokens) == esperado


_OFFSETS = dict(global_step=10, step_offset_acumulado=10, epoch_offset_acumulado=1.0,
                instancias_acumuladas=160, tokens_acumulados=5000)
_ACUMULADOS = {"step_offset_global": 10, "epoch_offset_global": 1.0,
               "instancias_acumuladas": 160, "tokens_acumulados": 5000}


def test_tracker_retomada_e_conclusao(tmp_path):
    tr = CurriculumTracker(str(tmp_path))
    assert tr.obter_estado_retomada(3) == (0, {})
    tr.iniciar_etapa(0, SimpleNamespace(alias="a", tipo="lora"))
    assert tr.obter_estado_retomada(3)[0] == 0            # running: retoma a mesma etapa
    tr.finalizar_etapa(0, "a", **_OFFSETS)
    assert tr.obter_estado_retomada(3) == (1, _ACUMULADOS)
    tr.marcar_conclusao(3, target_epochs=2.0)
    assert tr.is_concluido()
    assert tr.obter_estado_retomada(3) == (2, _ACUMULADOS)  # concluído e retomado: preserva os offsets
    assert tr.obter_estado_retomada(5) == (3, _ACUMULADOS)  # etapas acrescentadas: começa na primeira delas
    eventos = [json.loads(l)["event"] for l in Path(tr.metrics_file).read_text().splitlines()]
    assert eventos == ["etapa_inicio", "etapa_fim", "treinamento_concluido"]


def test_tracker_retomada_apos_falha(tmp_path):
    """Fluxo do trainer: etapa 0 concluída, etapa 1 iniciada e falha (ou falha de novo)."""
    tr = CurriculumTracker(str(tmp_path))
    tr.finalizar_etapa(0, "a", **_OFFSETS)
    tr.iniciar_etapa(1, SimpleNamespace(alias="b", tipo="lora"))
    tr.marcar_falha(1, "b", "OOM")
    assert tr.obter_estado_retomada(3) == (1, _ACUMULADOS)
    tr.iniciar_etapa(1, SimpleNamespace(alias="b", tipo="lora"))   # segunda tentativa
    tr.marcar_falha(1, "b", "OOM de novo")
    assert tr.obter_estado_retomada(3) == (1, _ACUMULADOS)


def test_tracker_retomada_apos_queda_no_meio_da_etapa(tmp_path):
    """Processo encerrado durante a etapa 1 (estado fica 'running', sem marcar_falha)."""
    tr = CurriculumTracker(str(tmp_path))
    tr.finalizar_etapa(0, "a", **_OFFSETS)
    tr.iniciar_etapa(1, SimpleNamespace(alias="b", tipo="lora"))
    assert tr.obter_estado_retomada(3) == (1, _ACUMULADOS)


def test_tracker_offsets_de_estado_antigo(tmp_path):
    """Estado sem offsets (treinos antigos): o fallback usa o último etapa_fim do jsonl."""
    tr = CurriculumTracker(str(tmp_path))
    tr.finalizar_etapa(0, "a", **_OFFSETS)
    tr.salvar_estado(current_step=1, status=CurriculumTracker.STATUS_FAILED, alias="b", erro="OOM")
    assert tr.obter_estado_retomada(3) == (1, _ACUMULADOS)
    # registros ainda mais antigos, só com global_step: recupera apenas os steps
    Path(tr.metrics_file).write_text(json.dumps({"event": "etapa_fim", "alias": "a", "global_step": 7}) + "\n")
    etapa_retomada, acum = tr.obter_estado_retomada(3)
    assert etapa_retomada == 1 and acum["step_offset_global"] == 7 and acum["epoch_offset_global"] == 0.0


# ---------------------------------------------------------------------------
# fusão
# ---------------------------------------------------------------------------

def _etapa(alias, pace=1, corte=-1, pct=-1.0, chaves=()):
    return SimpleNamespace(alias=alias, pace_epochs=pace, unfreeze_layers_from=corte,
                           unfreeze_layers_pct=pct, chaves_yaml=set(chaves))


def test_config_fusao():
    assert fz.processar_config_fusao({}).ativo is False
    cfg = fz.processar_config_fusao({"fusao": {"ativo": True, "tipo": "full", "learning_rate": 1e-5}})
    assert (cfg.ativo, cfg.tipo, cfg.learning_rate, cfg.seed_shuffle) == (True, "full", 1e-5, 3407)
    with pytest.raises(ValueError):
        fz.processar_config_fusao({"fusao": {"ativo": True, "tipo": "qlora"}})


def test_validar_fusao():
    ativo = fz.ConfigFusao(ativo=True)
    fz.validar_fusao(ativo, [_etapa("a", corte=20), _etapa("b", corte=10), _etapa("c", corte=0)])
    fz.validar_fusao(fz.ConfigFusao(ativo=False), [_etapa("a", chaves={"learning_rate"})])  # inativa: não valida
    with pytest.raises(ValueError, match="learning_rate"):
        fz.validar_fusao(ativo, [_etapa("a", chaves={"learning_rate"})])
    with pytest.raises(ValueError, match="pace_epochs"):
        fz.validar_fusao(ativo, [_etapa("a", pace=0)])
    with pytest.raises(ValueError, match="monotônico"):
        fz.validar_fusao(ativo, [_etapa("a", corte=10), _etapa("b", corte=20)])
    with pytest.raises(ValueError, match="primeira etapa"):
        fz.validar_fusao(ativo, [_etapa("a"), _etapa("b", corte=10)])


def test_corte_e_resolucao():
    assert fz.corte_da_etapa(_etapa("a", corte=5, pct=50.0)) == 50.0   # percentual tem precedência
    assert fz.corte_da_etapa(_etapa("a")) == -1.0
    assert fz.resolver_corte_meta(75, True, 28) == 21
    assert fz.resolver_corte_meta(5, False, 28) == 5
    assert fz.resolver_corte_meta(40, False, 28) == 28                  # clamp


class _Param:
    def __init__(self, n, treina=True):
        self.n, self.requires_grad = n, treina

    def numel(self):
        return self.n


class _Modelo:
    def __init__(self, n_layers):
        self._params = [(f"model.layers.{i}.mlp.weight", _Param(10)) for i in range(n_layers)]
        self._params += [("model.embed_tokens.weight", _Param(100)), ("model.norm.weight", _Param(1)),
                         ("model.layers.0.congelado", _Param(5, treina=False))]

    def named_parameters(self):
        return iter(self._params)


def test_grupos_de_gating():
    etapas = [_etapa("a", pct=50.0), _etapa("b", pct=0.0)]
    spans = [{"idx": 0, "unfreeze_corte": 50.0, "step_inicio": 0},
             {"idx": 1, "unfreeze_corte": 0.0, "step_inicio": 10}]
    grupos = fz.montar_grupos_gating(_Modelo(4), spans, n_layers=4, fusao_tipo="full", etapas=etapas)
    assert [(g["nome"], g["faixa"], g["ativacao"]) for g in grupos] == [
        ("gate_50%", (2, 4), 0), ("gate_0%", (0, 2), 10)]
    nomes = [[n for n, _ in g["params"]] for g in grupos]
    assert nomes[0] == ["model.norm.weight", "model.layers.2.mlp.weight", "model.layers.3.mlp.weight"]
    assert nomes[1] == ["model.layers.0.mlp.weight", "model.layers.1.mlp.weight", "model.embed_tokens.weight"]
    assert "gate_50%" in fz.tabela_grupos_gating(grupos, warmup_grupo_steps=5)
    assert fz.montar_grupos_gating(_Modelo(4), [{"idx": 0, "unfreeze_corte": -1, "step_inicio": 0}],
                                   n_layers=4, fusao_tipo="lora", etapas=[_etapa("a")]) is None


def test_hash_e_resume(tmp_path):
    cfg = fz.ConfigFusao(ativo=True)
    spans = [{"alias": "a", "idx": 0, "instancias_inicio": 0, "instancias_fim": 32,
              "unfreeze_corte": -1, "pace_epochs": 2, "step_inicio": 0}]
    h = fz.hash_fusao(cfg, spans, batch_efetivo=16, lr=2e-5, warmup_global=5)
    assert h == fz.hash_fusao(cfg, spans, batch_efetivo=16, lr=2e-5, warmup_global=5)
    assert h != fz.hash_fusao(cfg, spans, batch_efetivo=16, lr=1e-5, warmup_global=5)
    fz.verificar_hash_resume(str(tmp_path), "qualquer", tem_checkpoint=True)  # sem arquivo: só avisa
    fz.salvar_fusao_spans(str(tmp_path), spans, h)
    assert fz.carregar_fusao_spans(str(tmp_path))["spans"] == spans
    fz.verificar_hash_resume(str(tmp_path), h, tem_checkpoint=True)
    fz.verificar_hash_resume(str(tmp_path), "outro", tem_checkpoint=False)   # run novo: não confere
    with pytest.raises(ValueError, match="mudou desde o checkpoint"):
        fz.verificar_hash_resume(str(tmp_path), "outro", tem_checkpoint=True)


def test_dataset_fundido():
    datasets = pytest.importorskip("datasets")
    tamanhos = {"a": 10, "b": 6}
    etapas = [_etapa("a", pace=1, pct=50.0), _etapa("b", pace=2, pct=0.0)]
    ds, spans = fz.construir_dataset_fundido(
        etapas, fz.ConfigFusao(ativo=True),
        lambda e: datasets.Dataset.from_dict({"x": [f"{e.alias}{i}" for i in range(tamanhos[e.alias])]}),
        batch_efetivo=4)
    assert len(ds) == 10 + 2 * 6
    assert [(s["instancias_inicio"], s["instancias_fim"], s["step_inicio"]) for s in spans] == [(0, 10, 0), (10, 22, 2)]
    assert [x[0] for x in ds["x"][:10]] == ["a"] * 10 and sorted(ds["x"][10:16]) == sorted(ds["x"][16:])


# ---------------------------------------------------------------------------
# histórico e Ollama
# ---------------------------------------------------------------------------

def test_historico_registra_eventos(tmp_path):
    from lbds.treinamento.historico import HistoricoTreinamento
    yaml_path = tmp_path / "t.yaml"
    yaml_path.write_text("modelo: {}\n", encoding="utf-8")
    h = HistoricoTreinamento(str(tmp_path / "saida"), str(yaml_path))
    h.registrar_evento("Treinamento iniciado", "detalhe A")
    h.evento_reinicio("teste")
    texto = Path(h.eventos_path).read_text(encoding="utf-8")
    assert "Treinamento iniciado" in texto and "detalhe A" in texto
    assert Path(h.eventos_path).parent.name == "treinamento"


def test_template_ollama():
    pytest.importorskip("transformers")  # to_ollama lê o MODEL_TEMPLATE_MAP de chat_templates (stack de treino)
    from lbds.treinamento.to_ollama import detectar_template_ollama
    nome, template = detectar_template_ollama("Qwen2.5-0.5B-Instruct")
    assert nome and "{{" in template
    assert detectar_template_ollama("modelo-desconhecido-xyz") == (None, None)


# ---------------------------------------------------------------------------
# posição do melhor checkpoint: steps e épocas do treino inteiro, não só da última etapa
# ---------------------------------------------------------------------------

# Última de 4 etapas: 1724 steps e 6 épocas antes dela
ETAPA_FINAL = {"global_step": 1722, "epoch": 2.0, "step_offset": 1724, "epoch_offset": 6,
               "best_checkpoint": "checkpoint-03444", "best_checkpoint_step": 3444, "best_eval_loss": 0.17}
ETAPA_UNICA = {"global_step": 3444, "epoch": 4.0, "step_offset": 0, "epoch_offset": 0.0,
               "best_checkpoint": "checkpoint-03096", "best_checkpoint_step": 3096, "best_eval_loss": 0.16}


@pytest.mark.parametrize("stats, pct, epoca, steps, epocas", [
    (ETAPA_FINAL, 99.9, 8.0, "3446 (1722 nesta etapa)", "8.0 (2.0 nesta etapa)"),
    ({**ETAPA_FINAL, "best_checkpoint_step": 2585}, 75.0, 7.0, "3446 (1722 nesta etapa)", "8.0 (2.0 nesta etapa)"),
    (ETAPA_UNICA, 89.9, 3.6, "3444", "4.0"),
    # Modo fundido: um único trainer.train(), sem offsets
    ({k: v for k, v in ETAPA_UNICA.items() if "offset" not in k}, 89.9, 3.6, "3444", "4.0"),
])
def test_posicao_no_treino(stats, pct, epoca, steps, epocas):
    from lbds.treinamento.report import posicao_no_treino
    p = posicao_no_treino(stats)
    assert (round(p["pct_best"], 1), p["epoca_best"], p["steps"], p["epocas"]) == (pct, epoca, steps, epocas)


def test_posicao_no_treino_sem_melhor_checkpoint():
    from lbds.treinamento.report import posicao_no_treino
    p = posicao_no_treino({**ETAPA_FINAL, "best_checkpoint_step": None})
    assert p["steps_total"] == 3446 and p["pct_best"] is None and p["epoca_best"] is None
    assert posicao_no_treino({})["epocas"] == "?"


def test_relatorio_do_treino_usa_os_totais_do_treino(experimento):
    from lbds.treinamento.config import YamlTreinamento
    from lbds.treinamento.report import GeradorRelatorio
    gerador = GeradorRelatorio(YamlTreinamento(str(experimento)))
    os.makedirs(gerador.report_dir, exist_ok=True)
    gerador.gerar_relatorio(train_stats=ETAPA_FINAL)
    texto = Path(gerador.report_file).read_text(encoding="utf-8")
    assert "| Épocas Concluídas | 8.0 (2.0 nesta etapa) |" in texto
    assert "| Steps Totais | 3446 (1722 nesta etapa) |" in texto
    assert "| Posição no treinamento | 99.9% dos steps |" in texto


def test_resumo_do_treino_usa_os_totais_do_treino(experimento, tmp_path):
    for pacote in ("torch", "trl", "peft"):
        pytest.importorskip(pacote)  # trainer.py exige o stack de treino
    from lbds.treinamento.config import YamlTreinamento
    from lbds.treinamento.trainer import LLMsTrainer
    treino = SimpleNamespace(_yaml_config=YamlTreinamento(str(experimento)))

    def resumo(stats, is_best):
        LLMsTrainer._gerar_resumo_treino(treino, str(tmp_path), stats, is_best)
        return (tmp_path / "RESUMO_TREINO.md").read_text(encoding="utf-8")

    texto = resumo(ETAPA_FINAL, True)
    assert "| Step do best | 3444 de 3446 (99.9% do treino) |" in texto
    assert "| Época aprox. do best | ~8.0 |" in texto
    assert "| Épocas | 8.0 (2.0 nesta etapa) |" in texto
    assert "| Steps totais | 3446 (1722 nesta etapa) |" in texto
    texto = resumo(ETAPA_UNICA, True)
    assert "| Step do best | 3096 de 3444 (89.9% do treino) |" in texto and "nesta etapa" not in texto
    assert "| Step final | 3446 |" in resumo({**ETAPA_FINAL, "best_checkpoint": None}, False)
