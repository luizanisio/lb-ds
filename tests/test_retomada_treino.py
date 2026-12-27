# -*- coding: utf-8 -*-
"""Retomada do treino, com treinos reais de um modelo minúsculo (``apoio_treino``).

Cada época tem 6 steps e grava checkpoint a cada 2. ``legado`` simula treinos iniciados na 0.3.0, sem
``etapa.json`` nem ``modelo_salvo.json``.
"""
import json
import shutil

import pytest

for _pacote in ("torch", "trl", "peft"):
    pytest.importorskip(_pacote)  # stack de treino

import torch

if not torch.cuda.is_available():
    pytest.skip("o treino requer GPU", allow_module_level=True)

from apoio_treino import (Queda, checkpoints, como_na_030, criar_base, escrever_yaml, estado, iguais, tensores,
                          treinar)

legado = pytest.mark.parametrize("legado", [False, True], ids=["com_registro", "da_030"])


@pytest.fixture(scope="module")
def raiz(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("base_treino")
    criar_base(pasta)
    return pasta


@pytest.fixture(autouse=True)
def _sem_leitura_de_hardware(monkeypatch):
    from lbds.core.util import Util
    monkeypatch.setattr(Util, "dados_hardware", classmethod(lambda cls, incluir_gpu=True: {}))  # espera 2 s por leitura


def _exec(etapa, inicio, steps):
    return {"etapa": etapa, "inicio": inicio, "steps": steps}


def _cair_em(objeto, metodo, vez=1, antes=False):
    """Derruba o processo na ``vez``-ésima chamada do método, antes ou depois de executá-lo."""
    original, chamadas = getattr(objeto, metodo), []

    def executar(*args, **kwargs):
        chamadas.append(1)
        if len(chamadas) == vez and antes:
            raise Queda(metodo)
        saida = original(*args, **kwargs)
        if len(chamadas) == vez:
            raise Queda(metodo)
        return saida
    setattr(objeto, metodo, executar)


# --- queda no início e no meio da etapa ------------------------------------

@legado
@pytest.mark.parametrize("tipos", ["lora-lora", "full-full", "full-lora", "lora-full"])
def test_queda_no_inicio_da_etapa(raiz, tmp_path, tipos, legado):
    """A etapa 1 (6 steps) é menor que a 0 (12): o checkpoint errado faria com que fosse pulada."""
    a, b = tipos.split("-")
    y = escrever_yaml(raiz, tmp_path, [(a, 2), (b, 1)])
    treinar(y, etapa_queda=1, step_queda=1)
    if legado:
        como_na_030(tmp_path)
    antes = checkpoints(tmp_path)
    _, execucoes = treinar(y)
    assert execucoes == [_exec(1, 0, 6)]
    assert estado(tmp_path)["status"] == "finished" and estado(tmp_path)["step_offset_acumulado"] == 18
    assert set(antes) <= set(checkpoints(tmp_path))  # o melhor da etapa anterior continua lá


@legado
@pytest.mark.parametrize("tipo", ["lora", "full"])
def test_queda_no_meio_da_etapa(raiz, tmp_path, tipo, legado):
    y = escrever_yaml(raiz, tmp_path, [("lora", 1), (tipo, 2)])
    treinar(y, etapa_queda=1, step_queda=5)
    if legado:
        como_na_030(tmp_path)
    _, execucoes = treinar(y)
    assert execucoes == [_exec(1, 4, 8)]
    # As métricas do trecho já treinado ficam, sem repetição
    linhas = [json.loads(l) for l in next(tmp_path.glob("modelo/treinamento*/training_metrics.jsonl")).open()]
    evals = [r["step_global"] for r in linhas if r["event"] == "evaluate" and r["etapa_index"] == 1]
    assert sorted(set(evals)) == [8, 10, 12, 14, 16, 18] and evals.count(8) == evals.count(10) == 1


def test_sem_checkpoint_integro_usa_o_anterior_ou_refaz_a_etapa(raiz, tmp_path):
    y = escrever_yaml(raiz, tmp_path, [("lora", 1), ("lora", 1)])
    treinar(y, etapa_queda=1, step_queda=5)
    chkpt = tmp_path / "modelo" / "chkpt"
    (chkpt / "checkpoint-00010" / "trainer_state.json").unlink()
    _, execucoes = treinar(y, etapa_queda=1, step_queda=3)
    assert execucoes == [_exec(1, 2, 1)] and (chkpt / "recusados" / "checkpoint-00010").is_dir()

    pesos = chkpt / "checkpoint-00008" / "adapter_model.safetensors"
    pesos.write_bytes(pesos.read_bytes()[:-10])
    _, execucoes = treinar(y)
    assert execucoes == [_exec(1, 0, 6)]
    assert not [c for c in checkpoints(tmp_path) if len(c) != len("checkpoint-00000")]  # todos renomeados


def test_checkpoints_desativados_na_retomada(raiz, tmp_path):
    """Com resume_from_checkpoint: false a etapa recomeça; o melhor modelo é o da nova tentativa."""
    treinar(escrever_yaml(raiz, tmp_path, [("lora", 1)]), etapa_queda=0, step_queda=5)
    _, execucoes = treinar(escrever_yaml(raiz, tmp_path, [("lora", 1)], resume_from_checkpoint=False, seed=1))
    assert execucoes == [_exec(0, 0, 6)]
    assert checkpoints(tmp_path) == ["checkpoint-00002", "checkpoint-00004", "checkpoint-00006"]
    resumo = json.loads((tmp_path / "modelo" / "metrics_summary.json").read_text())
    assert iguais(tensores(tmp_path / "modelo"), tensores(tmp_path / "modelo" / "chkpt" / resumo["best_checkpoint"]))


def test_retomada_lora_com_troca_de_atencao_nao_mescla_o_adaptador(raiz, tmp_path):
    """full_com_sdpa recarrega o modelo na retomada: o LoRA da saída não pode ir para os pesos."""
    y = escrever_yaml(raiz, tmp_path, [("full", 1), ("lora", 1), ("lora", 1)], flash_attention_2=True, full_com_sdpa=True)
    treinar(y, etapa_queda=2, step_queda=3)
    _, execucoes = treinar(y, etapa_queda=2, step_queda=4)
    assert execucoes == [_exec(2, 2, 2)]
    assert not (tmp_path / "modelo" / "lora_mesclado.json").exists()


# --- melhor checkpoint -----------------------------------------------------

@legado
@pytest.mark.parametrize("etapas, melhor", [([("lora", 1), ("lora", 1)], "checkpoint-00010"),
                                            ([("full", 1), ("full", 1)], "checkpoint-00010"),
                                            ([("lora", 1)], "checkpoint-00004")])
def test_melhor_checkpoint_antes_da_queda(raiz, tmp_path, etapas, melhor, legado):
    """O melhor é o usado na retomada e nada melhora depois: é ele que tem de ser salvo."""
    y = escrever_yaml(raiz, tmp_path, etapas, save_checkpoints_qtd=1)
    treinar(y, etapa_queda=len(etapas) - 1, step_queda=5)
    if legado:
        como_na_030(tmp_path)
    pesos = tensores(tmp_path / "modelo" / "chkpt" / melhor)

    def so_piora(t):
        construir = t._build_trainer

        def com_loss_pior(*args, **kwargs):
            trainer = construir(*args, **kwargs)
            decidir = trainer._determine_best_metric
            trainer._determine_best_metric = lambda metrics, trial: decidir(
                {**metrics, "eval_loss": metrics["eval_loss"] + 100}, trial)
            return trainer
        t._build_trainer = com_loss_pior

    treinar(y, preparar=so_piora)
    assert iguais({k: v for k, v in tensores(tmp_path / "modelo").items()}, pesos)
    resumo = json.loads((tmp_path / "modelo" / "metrics_summary.json").read_text())
    assert resumo["best_checkpoint"] == melhor and resumo["best_verificado"] is True
    assert resumo["best_checkpoint_tokens"]
    assert melhor in checkpoints(tmp_path)


# --- queda entre salvar o modelo e concluir a etapa ------------------------

@pytest.mark.parametrize("tipos, etapa", [("full-full", 0), ("lora-full", 0), ("full-lora", 1), ("lora", 0)])
def test_queda_depois_de_salvar_o_modelo(raiz, tmp_path, tipos, etapa):
    tipos = tipos.split("-")
    y = escrever_yaml(raiz, tmp_path, [(t, 1) for t in tipos])

    def derruba(t):
        finalizar = t._tracker.finalizar_etapa
        t._tracker.finalizar_etapa = lambda step_index, **kw: (
            (_ for _ in ()).throw(Queda()) if step_index == etapa else finalizar(step_index=step_index, **kw))

    treinar(y, preparar=derruba)
    assert estado(tmp_path)["status"] == "running"
    salvo = tensores(tmp_path / "modelo")
    _, execucoes = treinar(y)
    assert execucoes == [_exec(i, 0, 6) for i in range(etapa + 1, len(tipos))]
    if etapa == len(tipos) - 1:
        assert iguais(tensores(tmp_path / "modelo"), salvo)
    final = estado(tmp_path)
    assert final["status"] == "finished" and final["step_offset_acumulado"] == 6 * len(tipos)
    fins = [json.loads(l) for l in (tmp_path / "modelo" / "curriculum_metrics.jsonl").open() if '"etapa_fim"' in l]
    assert [f["global_step"] for f in fins] == [6] * len(tipos)


def test_queda_no_encerramento_do_treino(raiz, tmp_path):
    y = escrever_yaml(raiz, tmp_path, [("full", 1), ("lora", 1)])
    treinar(y, preparar=lambda t: _cair_em(t._tracker, "marcar_conclusao", antes=True))
    assert estado(tmp_path)["status"] == "completed"
    _, execucoes = treinar(y)
    assert execucoes == [] and estado(tmp_path)["status"] == "finished"


def test_queda_no_meio_do_salvamento(raiz, tmp_path):
    y = escrever_yaml(raiz, tmp_path, [("full", 1), ("full", 1)])

    def derruba(t):
        salvar = t._save_model

        def na_segunda_etapa(*args, **kwargs):
            if t._etapa_index_atual == 1:
                _cair_em(t.model, "save_pretrained")
            return salvar(*args, **kwargs)
        t._save_model = na_segunda_etapa

    treinar(y, preparar=derruba)
    copia = tmp_path.parent / f"{tmp_path.name}_copia"
    shutil.copytree(tmp_path / "modelo", copia)
    # Com checkpoint, a etapa termina dele
    _, execucoes = treinar(y)
    assert execucoes == [_exec(1, 6, 0)] and estado(tmp_path)["status"] == "finished"
    # Sem checkpoint, os pesos da saída já são os da etapa: não dá para refazê-la sobre eles
    shutil.rmtree(tmp_path / "modelo")
    shutil.copytree(copia, tmp_path / "modelo")
    shutil.rmtree(tmp_path / "modelo" / "chkpt")
    with pytest.raises(RuntimeError, match="não pode ser refeita do início"):
        treinar(y)
    assert iguais(tensores(tmp_path / "modelo"), tensores(copia))


# --- mais épocas ou etapas depois de concluído -----------------------------

@legado
@pytest.mark.parametrize("antes, depois, etapa", [([("lora", 1)], [("lora", 2)], 0),
                                                  ([("full", 1)], [("full", 2)], 0),
                                                  ([("full", 1), ("full", 1)], [("full", 1), ("full", 2)], 1)])
def test_mais_epocas_continuam_do_checkpoint(raiz, tmp_path, antes, depois, etapa, legado):
    treinar(escrever_yaml(raiz, tmp_path, antes))
    if legado:
        como_na_030(tmp_path)
    y = escrever_yaml(raiz, tmp_path, depois)
    _, execucoes = treinar(y, etapa_queda=etapa, step_queda=9)
    assert execucoes == [_exec(etapa, 6, 3)]
    if legado:
        como_na_030(tmp_path)
    _, execucoes = treinar(y)  # queda durante a extensão
    assert execucoes == [_exec(etapa, 8, 4)]
    # Cada step conta uma vez, como num treino feito de uma vez só
    final, total = estado(tmp_path), 6 * (etapa + 2)
    assert final["status"] == "finished"
    assert (final["step_offset_acumulado"], final["epoch_offset_acumulado"], final["instancias_acumuladas"]) == (
        total, etapa + 2, 2 * total)
    assert checkpoints(tmp_path)[-1] == f"checkpoint-{total:05d}"
    linhas = [json.loads(l) for l in next(tmp_path.glob("modelo/treinamento*/training_metrics.jsonl")).open()]
    por_step = {(r["step_global"], r["instancias_acumuladas"], r["tokens_acumulados"])
                for r in linhas if r["event"] == "evaluate"}
    assert sorted(s for s, _, _ in por_step) == list(range(2, total + 1, 2))  # um só valor por step
    assert all(i == 2 * s for s, i, _ in por_step)
    ultimo = max(por_step)
    assert final["tokens_acumulados"] == pytest.approx(ultimo[2], rel=0.01)


def test_mais_epocas_sem_queda_equivalem_ao_treino_direto(raiz, tmp_path):
    treinar(escrever_yaml(raiz, tmp_path / "a", [("full", 1), ("full", 1)]))
    _, execucoes = treinar(escrever_yaml(raiz, tmp_path / "a", [("full", 1), ("full", 2)]))
    assert execucoes == [_exec(1, 6, 6)]
    treinar(escrever_yaml(raiz, tmp_path / "b", [("full", 1), ("full", 2)]))
    acumulados = [{k: v for k, v in estado(tmp_path / x).items() if "acumulad" in k} for x in "ab"]
    assert acumulados[0] == acumulados[1] and len(acumulados[0]) == 4
    assert checkpoints(tmp_path / "a")[-1] == checkpoints(tmp_path / "b")[-1]


def test_mais_epocas_com_lora_mesclado_refazem_a_ultima_etapa(raiz, tmp_path):
    treinar(escrever_yaml(raiz, tmp_path, [("full", 1), ("lora", 1)]))
    y = escrever_yaml(raiz, tmp_path, [("full", 1), ("lora", 2)])
    _, execucoes = treinar(y, etapa_queda=1, step_queda=1)
    assert execucoes == [_exec(1, 0, 1)]
    _, execucoes = treinar(y, etapa_queda=1, step_queda=3)  # caiu antes do 1º checkpoint: refaz
    assert execucoes == [_exec(1, 0, 3)]
    _, execucoes = treinar(y)
    assert execucoes == [_exec(1, 2, 10)]
    assert estado(tmp_path)["step_offset_acumulado"] == 24  # 6 + 6 e mais 12 sobre o modelo salvo


@legado
def test_etapa_nova_depois_de_concluido(raiz, tmp_path, legado):
    treinar(escrever_yaml(raiz, tmp_path, [("lora", 2)]))
    if legado:
        como_na_030(tmp_path)
    _, execucoes = treinar(escrever_yaml(raiz, tmp_path, [("lora", 2), ("lora", 1)]))
    assert execucoes == [_exec(1, 0, 6)]


@pytest.mark.parametrize("novas", ["lora-lora", "full-lora"])
def test_varias_etapas_novas_depois_de_concluido(raiz, tmp_path, novas):
    """Todas as etapas acrescentadas rodam, em ordem, e uma queda na segunda não repete a primeira."""
    treinar(escrever_yaml(raiz, tmp_path, [("lora", 2)]))
    y = escrever_yaml(raiz, tmp_path, [("lora", 2)] + [(t, 1) for t in novas.split("-")])
    _, execucoes = treinar(y, etapa_queda=2, step_queda=1)
    assert execucoes == [_exec(1, 0, 6), _exec(2, 0, 1)]
    _, execucoes = treinar(y)
    assert execucoes == [_exec(2, 0, 6)]
    assert estado(tmp_path)["status"] == "finished" and estado(tmp_path)["step_offset_acumulado"] == 24


# --- modo fusão e falhas ---------------------------------------------------

@legado
def test_retomada_no_modo_fusao(raiz, tmp_path, legado):
    y = escrever_yaml(raiz, tmp_path, [("lora", 1), ("lora", 1)],
                      fusao={"ativo": True, "tipo": "lora", "learning_rate": 0.01})
    treinar(y, etapa_queda=0, step_queda=5)
    if legado:
        for arq in tmp_path.glob("modelo/chkpt/checkpoint-*/etapa.json"):
            arq.unlink()
    _, execucoes = treinar(y)
    assert execucoes == [_exec(0, 4, 8)]


@pytest.mark.parametrize("fusao", [None, {"ativo": True, "tipo": "lora", "learning_rate": 0.01}])
def test_falha_ao_carregar_o_checkpoint_para_o_treino(raiz, tmp_path, fusao):
    y = escrever_yaml(raiz, tmp_path, [("lora", 1)], fusao=fusao)
    treinar(y, etapa_queda=0, step_queda=5)

    def falha(t):
        construir = t._build_trainer

        def sem_carga(*args, **kwargs):
            trainer = construir(*args, **kwargs)
            trainer._load_from_checkpoint = lambda *a, **k: (_ for _ in ()).throw(ValueError("size mismatch"))
            return trainer
        t._build_trainer = sem_carga

    with pytest.raises(RuntimeError, match="Não foi possível retomar do checkpoint.*size mismatch"):
        treinar(y, preparar=falha)
    assert not (tmp_path / "modelo" / "adapter_model.safetensors").exists()
    _, execucoes = treinar(y)
    assert execucoes == [_exec(0, 4, 2 if not fusao else 2)]


def test_erro_durante_o_treino_retomado_nao_vira_falha_de_checkpoint(raiz, tmp_path):
    y = escrever_yaml(raiz, tmp_path, [("lora", 1)])
    treinar(y, etapa_queda=0, step_queda=3)

    def falha(t):
        construir = t._build_trainer

        def oom(*args, **kwargs):
            trainer = construir(*args, **kwargs)
            passo, chamadas = trainer.training_step, []

            def estoura(*a, **k):
                chamadas.append(1)
                if len(chamadas) == 2:
                    raise ValueError("CUDA out of memory")
                return passo(*a, **k)
            trainer.training_step = estoura
            return trainer
        t._build_trainer = oom

    with pytest.raises(ValueError, match="out of memory"):
        treinar(y, preparar=falha)
    assert estado(tmp_path)["status"] == "failed"
