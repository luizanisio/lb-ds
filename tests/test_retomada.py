# -*- coding: utf-8 -*-
"""Escolha do checkpoint na retomada (``retomada.py``), sem stack de treino."""
import json
import os
import zipfile
from types import SimpleNamespace

import pytest

from lbds.treinamento import retomada as rt
from lbds.treinamento.pipeline import CurriculumTracker

LORA0 = {"etapa_index": 0, "alias": "a", "tipo": "lora", "fusao": False}
LORA1 = {"etapa_index": 1, "alias": "b", "tipo": "lora", "fusao": False}


def _safetensors(arquivo, tamanho=16):
    cabecalho = json.dumps({"w": {"dtype": "F32", "shape": [tamanho // 4], "data_offsets": [0, tamanho]}}).encode()
    arquivo.write_bytes(len(cabecalho).to_bytes(8, "little") + cabecalho + bytes(tamanho))


def _zip(arquivo):
    with zipfile.ZipFile(arquivo, "w") as z:
        z.writestr("data.pkl", "x")


def _checkpoint(chkpt, step, global_step, etapa=None, **estado):
    """Checkpoint com o step do treino inteiro no nome; ``etapa=None`` é um da 0.3.0 (sem etapa.json)."""
    pasta = chkpt / f"checkpoint-{step:05d}"
    pasta.mkdir(parents=True)
    _safetensors(pasta / "adapter_model.safetensors")
    for arq in ("training_args.bin", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        _zip(pasta / arq)
    (pasta / rt.ARQ_ESTADO_HF).write_text(json.dumps({"global_step": global_step, **estado}))
    if etapa:
        rt.marcar_etapa(str(pasta), etapa, global_step, step - global_step)
    return str(pasta)


registro = pytest.mark.parametrize("com_registro", [True, False], ids=["etapa.json", "da_030"])


@registro
def test_checkpoint_da_etapa_atual(tmp_path, com_registro):
    _checkpoint(tmp_path, 12, 12, com_registro and LORA0)
    _checkpoint(tmp_path, 14, 2, com_registro and LORA1)
    certo = _checkpoint(tmp_path, 16, 4, com_registro and LORA1)
    escolha = rt.escolher_checkpoint(str(tmp_path), LORA1, {12})
    assert (escolha.step, escolha.caminho, escolha.recusados) == (16, certo, [])


@registro
@pytest.mark.parametrize("step, global_step", [(36, 24), (36, 12), (48, 12)])
def test_checkpoint_de_outra_etapa(tmp_path, step, global_step, com_registro):
    caminho = _checkpoint(tmp_path, step, global_step, com_registro and LORA0)
    escolha = rt.escolher_checkpoint(str(tmp_path), LORA1, {step})
    assert escolha.caminho is None
    (_, recusado, motivo), = escolha.recusados
    assert recusado == caminho and ("é da etapa 1 ('a')" if com_registro else "é de outra etapa") in motivo


def test_etapa_json_vale_mais_que_o_nome(tmp_path):
    _checkpoint(tmp_path, 16, 4, LORA0)  # pelo nome e pelo offset, passaria por um da etapa 1
    assert rt.escolher_checkpoint(str(tmp_path), LORA1, {12}).caminho is None


@pytest.mark.parametrize("mudanca", [{"tipo": "full"}, {"fusao": True}])
def test_etapa_com_outro_regime(tmp_path, mudanca):
    _checkpoint(tmp_path, 4, 4, LORA0)
    assert rt.escolher_checkpoint(str(tmp_path), {**LORA0, **mudanca}, {0}).caminho is None


@registro
@pytest.mark.parametrize("dano", ["sem_estado", "estado_cortado", "sem_pesos", "pesos_cortados", "otimizador_cortado",
                                  "falta_uma_parte"])
def test_checkpoint_incompleto_usa_o_anterior(tmp_path, dano, com_registro):
    bom = _checkpoint(tmp_path, 14, 2, com_registro and LORA1)
    ruim = tmp_path / os.path.basename(_checkpoint(tmp_path, 16, 4, com_registro and LORA1))
    pesos = ruim / "adapter_model.safetensors"
    if dano == "sem_estado":
        (ruim / rt.ARQ_ESTADO_HF).unlink()
    elif dano == "estado_cortado":
        (ruim / rt.ARQ_ESTADO_HF).write_text('{"global_step": 4, "log')
    elif dano == "sem_pesos":
        pesos.unlink()
    elif dano == "pesos_cortados":
        pesos.write_bytes(pesos.read_bytes()[:-1])
    elif dano == "otimizador_cortado":
        (ruim / "optimizer.pt").write_bytes((ruim / "optimizer.pt").read_bytes()[:20])
    else:
        (ruim / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model-2.safetensors"}}))
    escolha = rt.escolher_checkpoint(str(tmp_path), LORA1, {12})
    assert escolha.caminho == bom and [r[1] for r in escolha.recusados] == [str(ruim)]


def test_etapa_json_ilegivel_ou_divergente(tmp_path):
    a = _checkpoint(tmp_path, 14, 2, LORA1)
    b = _checkpoint(tmp_path, 16, 4, LORA1)
    with open(os.path.join(a, rt.ARQ_ETAPA), "w") as f:
        f.write("{")
    with open(os.path.join(b, rt.ARQ_ESTADO_HF), "w") as f:
        json.dump({"global_step": 6}, f)
    motivos = [r[2] for r in rt.escolher_checkpoint(str(tmp_path), LORA1, {12}).recusados]
    assert "divergem" in motivos[0] and "ilegível" in motivos[1]


def test_pasta_nao_renomeada_de_etapa_posterior(tmp_path):
    """Queda entre gravar e renomear: o nome ainda tem o step da etapa, sem o offset."""
    _checkpoint(tmp_path, 36, 36)
    assert rt.escolher_checkpoint(str(tmp_path), LORA1, {10}).caminho is None
    assert rt.escolher_checkpoint(str(tmp_path), LORA0, {0}).step == 36


def test_lora_ja_mesclado(tmp_path):
    _checkpoint(tmp_path, 12, 12, LORA0)
    assert rt.escolher_checkpoint(str(tmp_path), LORA0, {0}, step_mesclado=12).caminho is None


def test_offsets_de_treino_estendido(tmp_path):
    tr = CurriculumTracker(str(tmp_path))
    fim = lambda i, passos, total: tr.finalizar_etapa(i, "x", global_step=passos, step_offset_acumulado=total)
    etapa = SimpleNamespace(alias="x", tipo="lora")
    tr.iniciar_etapa(0, etapa); fim(0, 12, 12)
    tr.iniciar_etapa(1, etapa); fim(1, 6, 18)
    tr.marcar_conclusao(2)
    tr.iniciar_etapa(1, etapa)
    assert tr.offsets_da_etapa(1) == {12, 18} and tr.offsets_da_etapa(0) == {0} and tr.offsets_da_etapa(2) == set()
    chkpt = tmp_path / "chkpt"
    certo = _checkpoint(chkpt, 18, 6)
    assert rt.escolher_checkpoint(str(chkpt), LORA1, tr.offsets_da_etapa(1)).caminho == certo


def test_descartar_nao_sobrescreve(tmp_path):
    a = rt.descartar_checkpoint(_checkpoint(tmp_path, 2, 2))
    b = rt.descartar_checkpoint(_checkpoint(tmp_path, 2, 2))
    assert a != b and os.path.isdir(a) and os.path.isdir(b) and rt.listar_checkpoints(str(tmp_path)) == []


# --- melhor checkpoint -----------------------------------------------------

def _melhor(caminho):
    return json.loads(open(os.path.join(caminho, rt.ARQ_ESTADO_HF)).read())


def test_melhor_com_o_nome_anterior_a_renomeacao(tmp_path):
    _checkpoint(tmp_path, 24, 24, LORA0)  # outra etapa, com o nome que o HF registrou
    c = _checkpoint(tmp_path, 48, 24, LORA1, best_model_checkpoint="/outra/chkpt/checkpoint-24", best_global_step=24,
                    best_metric=0.5)
    assert "checkpoint-00048" in rt.corrigir_melhor(c, LORA1, {24})
    assert _melhor(c)["best_model_checkpoint"] == c and _melhor(c)["best_metric"] == 0.5
    assert rt.corrigir_melhor(c, LORA1, {24}) == ""


def test_melhor_que_sumiu_da_lugar_ao_melhor_dos_que_restam(tmp_path):
    historico = [{"step": s, "eval_loss": l} for s, l in ((2, 0.1), (4, 0.3), (6, 0.4))]
    dados = dict(best_model_checkpoint="x/checkpoint-00014", best_global_step=2, best_metric=0.1, log_history=historico)
    restante = _checkpoint(tmp_path, 16, 4, LORA1)
    c = _checkpoint(tmp_path, 18, 6, LORA1, **dados)
    assert "não está mais no disco" in rt.corrigir_melhor(c, LORA1, {12})
    novo = _melhor(c)
    assert (novo["best_model_checkpoint"], novo["best_metric"], novo["best_global_step"]) == (restante, 0.3, 4)


@registro
def test_limpeza_da_etapa_anterior_preserva_o_melhor(tmp_path, com_registro):
    pytest.importorskip("trl")
    from lbds.treinamento.trainer import CheckpointRenameCallback
    # A cada checkpoint, o melhor até ali: 2, 4, 4 e 4
    for step, melhor in ((2, 2), (4, 4), (6, 4), (8, 4)):
        # com registro, o caminho já está certo; na 0.3.0, o próprio checkpoint aparece com o nome antigo
        nome = f"checkpoint-{melhor}" if step == melhor and not com_registro else f"checkpoint-{12 + melhor:05d}"
        _checkpoint(tmp_path, 12 + step, step, com_registro and LORA1, best_model_checkpoint=str(tmp_path / nome),
                    best_global_step=melhor, best_metric=1 / melhor)
    _checkpoint(tmp_path, 12, 12, com_registro and LORA0)
    CheckpointRenameCallback.limpar_checkpoints_etapa_anterior(str(tmp_path), 12, 20)
    assert [s for s, _ in rt.listar_checkpoints(str(tmp_path))] == [12, 16]


# --- modelo salvo ----------------------------------------------------------

def test_merge_concluido_encerra_a_gravacao(tmp_path):
    ident = rt.registrar_modelo(str(tmp_path), rt.GRAVANDO, etapa_index=1)
    merge = tmp_path / "lora_mesclado.json"
    for dados, esperado in (({"concluido": True, "gravacao_id": "outra"}, rt.GRAVANDO),
                            ({"concluido": False, "gravacao_id": ident}, rt.GRAVANDO),
                            ({"concluido": True, "gravacao_id": ident}, rt.COMPLETO)):
        merge.write_text(json.dumps(dados))
        assert rt.ler_modelo(str(tmp_path), merge.name)["estado"] == esperado


def test_modelo_da_030_e_de_antes_da_etapa(tmp_path):
    """Etapa que começou no step 12, no instante 1000."""
    pesos, resumo = tmp_path / "model.safetensors", tmp_path / "metrics_summary.json"
    pesos.write_text("x")
    os.utime(pesos, (900, 900))
    anterior = lambda grava=True: rt.modelo_e_anterior_a_etapa(str(tmp_path), 12, 1000, grava)
    assert anterior()
    # Pesos posteriores ao início da etapa: gravados por ela ou copiados
    os.utime(pesos, (1100, 1100))
    assert anterior() and not anterior(grava=False)  # sem nenhum checkpoint, a etapa não chegou ao fim
    _checkpoint(tmp_path / "chkpt", 14, 2)
    assert not anterior()
    resumo.write_text(json.dumps({"step_offset": 0, "global_step": 12}))
    os.utime(resumo, (1100, 1100))
    assert anterior()
    os.utime(resumo, (1050, 1050))  # um salvamento posterior ao do resumo não terminou
    assert not anterior()
    resumo.write_text(json.dumps({"step_offset": 12, "global_step": 6}))
    os.utime(resumo, (1100, 1100))
    assert not anterior()


# --- reset -----------------------------------------------------------------

@pytest.mark.parametrize("com_modelo", [True, False])
def test_reset_limpa_o_estado_da_retomada(tmp_path, com_modelo):
    from apoio_treino import escrever_yaml
    from lbds.treinamento.actions import executar_reset
    arq_yaml = escrever_yaml(tmp_path, tmp_path, [("lora", 1), ("lora", 1)])
    saida = tmp_path / "modelo"
    saida.mkdir()
    CurriculumTracker(str(saida)).iniciar_etapa(1, SimpleNamespace(alias="b", tipo="lora"))
    if com_modelo:
        rt.registrar_modelo(str(saida), rt.COMPLETO)
        rt.descartar_checkpoint(_checkpoint(saida / "chkpt", 2, 2))
        _checkpoint(saida / "chkpt", 4, 4, LORA0)
    assert executar_reset(arq_yaml, confirmar=False) is True
    assert not [a for a in os.listdir(saida) if a.endswith((".json", ".jsonl"))]
    assert not com_modelo or os.listdir(saida / "chkpt") == []
