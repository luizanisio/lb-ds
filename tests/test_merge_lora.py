# -*- coding: utf-8 -*-
"""Pipelines mistos (LoRA + Full): o modelo salvo tem de conter o que o LoRA aprendeu, uma única vez."""
import json
import os
from types import SimpleNamespace

import pytest

for _pacote in ("torch", "trl", "peft"):
    pytest.importorskip(_pacote)  # stack de treino

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from lbds.treinamento.model_loader import ARQ_LORA_MESCLADO, ModelLoader
from lbds.treinamento.trainer import LLMsTrainer

IDS = torch.arange(1, 9).unsqueeze(0)


def _base(pasta, shard="5GB", semente=0):
    torch.manual_seed(semente)
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
    Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(pasta, max_shard_size=shard)
    return str(pasta)


def _abrir(pasta):
    return AutoModelForCausalLM.from_pretrained(pasta, dtype=torch.float32).eval()


def _com_lora(pasta, forca=0.05):
    """Modelo com um LoRA "treinado" (lora_B começa em zero, isto é, sem efeito)."""
    torch.manual_seed(1)
    m = get_peft_model(_abrir(pasta), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"]))
    for nome, p in m.named_parameters():
        if "lora_B" in nome:
            torch.nn.init.normal_(p, std=forca)
    return m.eval()


def _logits(m):
    with torch.no_grad():
        return m(IDS).logits


def _treinador(saida, tipos, etapa, model, base):
    """LLMsTrainer só com o que o salvamento usa (o __init__ carrega modelo e datasets)."""
    t = LLMsTrainer.__new__(LLMsTrainer)
    t._yaml_config = SimpleNamespace(modelo=SimpleNamespace(saida=str(saida)),
                                     treinamento=SimpleNamespace(resume_from_checkpoint=True))
    t._etapas = [SimpleNamespace(tipo=x, alias=x) for x in tipos]
    t._pipeline_tem_full = "full" in tipos
    t._etapa_index_atual, t._base_pesos, t.model = etapa, str(base), model
    t._lora_applied, t.trainer, t.save_checkpoints = isinstance(model, PeftModel), None, True
    t.tokenizer = SimpleNamespace(save_pretrained=lambda pasta: None)
    t._tracker = SimpleNamespace(offsets_da_etapa=lambda i: {0})
    t._historico = SimpleNamespace(evento_modelo_salvo=lambda *a: None, evento_checkpoint_encontrado=lambda *a: None)
    return t


def _checkpoint(saida, step):
    pasta = saida / "chkpt" / f"checkpoint-{step:05d}"
    pasta.mkdir(parents=True)
    (pasta / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    save_file({"w": torch.zeros(1)}, pasta / "adapter_model.safetensors")
    return str(pasta)


@pytest.mark.parametrize("shard", ["5GB", "3KB"])
@pytest.mark.parametrize("mesma_pasta", [False, True])
def test_modelo_mesclado_responde_como_base_mais_lora(tmp_path, shard, mesma_pasta):
    base = _base(tmp_path / "base", shard)
    assert (tmp_path / "base" / "model.safetensors.index.json").exists() is (shard == "3KB")
    m = _com_lora(base)
    esperado, sem_lora = _logits(m), _logits(_abrir(base))
    saida = base if mesma_pasta else str(tmp_path / "saida")
    m.save_pretrained(saida)  # adaptador do salvamento de segurança
    assert ModelLoader.salvar_lora_mesclado(m, base, saida) == 6
    obtido = _logits(_abrir(saida))
    assert (esperado - sem_lora).abs().max() > 0.05
    assert torch.allclose(obtido, esperado, atol=0.02)
    assert torch.equal(_logits(m), esperado)  # o modelo em memória não muda
    assert not [a for a in os.listdir(saida) if a.startswith(("adapter", "_merge"))]


def test_merge_incompleto_falha_sem_alterar_a_saida(tmp_path):
    base = _base(tmp_path / "base")
    m = _com_lora(base)
    m.base_model.model.outra = m.base_model.model.model.layers[0].self_attn.q_proj  # não existe na base
    m.base_model.model.model.layers[0].self_attn.q_proj = torch.nn.Identity()
    antes = {a: (tmp_path / "base" / a).read_bytes() for a in os.listdir(base)}
    with pytest.raises(RuntimeError, match="incompleto"):
        ModelLoader.salvar_lora_mesclado(m, base, base)
    assert {a: (tmp_path / "base" / a).read_bytes() for a in os.listdir(base)} == antes


def test_merge_interrompido_na_troca_impede_a_retomada(tmp_path, monkeypatch):
    saida = tmp_path / "saida"
    base = _base(saida)
    t = _treinador(saida, ["full", "lora"], 1, _com_lora(base), base)
    troca = os.replace

    def falha_nos_pesos(origem, destino):
        if str(destino).endswith(".safetensors"):
            raise OSError("processo interrompido")
        troca(origem, destino)

    monkeypatch.setattr(os, "replace", falha_nos_pesos)
    with pytest.raises(OSError):
        t._save_model()
    monkeypatch.undo()
    assert json.loads((saida / ARQ_LORA_MESCLADO).read_text())["concluido"] is False
    with pytest.raises(RuntimeError, match="interrompido"):
        t._step_lora_mesclado()  # conferido por _load_model, antes de carregar a pasta de saída


@pytest.mark.parametrize("tipos, etapa", [(["full", "lora"], 1), (["lora", "full"], 0), (["full", "lora", "lora"], 2)])
def test_fim_da_sequencia_lora_salva_o_modelo_completo(tmp_path, tipos, etapa):
    base = _base(tmp_path / "saida" if etapa else tmp_path / "hf")
    saida = tmp_path / "saida"
    m = _com_lora(base)
    esperado = _logits(m)
    ultimo = _checkpoint(saida, 8)
    t = _treinador(saida, tipos, etapa, m, base)

    t._save_model(final=False)  # antes do último eval: só o adaptador; ainda dá para retomar
    assert (saida / "adapter_config.json").exists() and t._find_latest_checkpoint(etapa) == ultimo
    t._save_model()
    t._save_model()  # repetir não aplica o LoRA em dobro
    assert torch.allclose(_logits(_abrir(saida)), esperado, atol=0.02)
    assert not (saida / "adapter_config.json").exists()
    registro = json.loads((saida / ARQ_LORA_MESCLADO).read_text())
    assert registro["ultimo_checkpoint_step"] == 8 and registro["concluido"] is True

    assert t._find_latest_checkpoint(etapa) is None  # o LoRA do step 8 já está nos pesos salvos
    novo = _checkpoint(saida, 9)
    assert t._find_latest_checkpoint(etapa) == novo


def test_entre_etapas_lora_a_base_do_adaptador_e_preservada(tmp_path):
    saida = tmp_path / "saida"
    base = _base(saida)
    pesos = (saida / "model.safetensors").read_bytes()
    m = _com_lora(base)
    _treinador(saida, ["full", "lora", "lora"], 1, m, base)._save_model()
    assert (saida / "model.safetensors").read_bytes() == pesos
    assert torch.allclose(_logits(PeftModel.from_pretrained(_abrir(saida), saida).eval()), _logits(m), atol=1e-5)


def test_pipeline_so_lora_salva_apenas_o_adaptador(tmp_path):
    base = _base(tmp_path / "hf")
    _treinador(tmp_path / "saida", ["lora"], 0, _com_lora(base), base)._save_model()
    arquivos = os.listdir(tmp_path / "saida")
    assert "adapter_model.safetensors" in arquivos and "model.safetensors" not in arquivos


def test_full_vira_a_base_do_lora_seguinte(tmp_path):
    base = _base(tmp_path / "hf")
    t = _treinador(tmp_path / "saida", ["full", "lora"], 0, _abrir(base), base)
    t._save_model()
    assert t._base_pesos == str(tmp_path / "saida")


class _TrainerDeTeste:
    """O que _avaliar_modelo_mesclado usa do trainer do HF."""

    def __init__(self, model, falha=False):
        self.model = self.model_wrapped = model
        self.optimizer = self.lr_scheduler = object()
        self.args = SimpleNamespace(load_best_model_at_end=False)
        self.state = SimpleNamespace(best_model_checkpoint=None)
        self.eval_dataset = "validacao da etapa"
        self.callback_handler = SimpleNamespace(callbacks=[object()])  # callback de métricas do lbds
        self.accelerator = SimpleNamespace(free_memory=lambda: None)
        self.falha, self.chamadas = falha, []

    def evaluate(self, eval_dataset=None, metric_key_prefix="eval"):
        if self.falha:
            raise RuntimeError("CUDA out of memory")
        self.chamadas.append((eval_dataset, list(self.callback_handler.callbacks), type(self.model)))
        with torch.no_grad():
            return {f"{metric_key_prefix}_loss": self.model(IDS, labels=IDS).loss.item()}


def _pronto_para_avaliar(tmp_path, tipos=("full", "lora"), falha=False):
    saida = tmp_path / "saida"
    base = _base(saida if "full" in tipos else tmp_path / "hf")
    m = _com_lora(base, forca=0.3)
    with torch.no_grad():
        em_memoria = m(IDS, labels=IDS).loss.item()
    t = _treinador(saida, list(tipos), len(tipos) - 1, m, base)
    t._save_model()
    t.trainer, t.eval_ds, t.eval_ds_global, t._global_eval_callback = _TrainerDeTeste(m, falha), [1], None, None
    t._historico.registrar_evento = lambda *a: None
    t._gerar_resumo_treino = lambda *a: None
    t._carregar_modelo_da_saida = lambda nbits, tipo: setattr(t, "model", _abrir(saida))
    return t, saida, em_memoria


def test_modelo_mesclado_e_avaliado_no_fim_do_treino(tmp_path):
    t, saida, em_memoria = _pronto_para_avaliar(tmp_path)
    stats = {"eval_loss": em_memoria}
    t._avaliar_modelo_mesclado(stats)

    (dataset, callbacks, tipo_modelo), = t.trainer.chamadas
    assert dataset == "validacao da etapa" and callbacks == []  # nada vai para as curvas do treino
    assert tipo_modelo is Qwen2ForCausalLM  # o modelo gravado, sem adaptador
    assert stats["eval_loss_mesclado"] == pytest.approx(em_memoria, abs=0.02)
    assert stats["eval_loss_mesclado_conjunto"] == "etapa"
    assert json.loads((saida / "metrics_summary.json").read_text())["eval_loss_mesclado"] == stats["eval_loss_mesclado"]
    assert t._lora_applied is False and t._base_pesos == str(saida)


def test_sem_merge_ou_com_falha_o_treino_termina_sem_o_eval_do_mesclado(tmp_path):
    t, _, _ = _pronto_para_avaliar(tmp_path / "so_lora", tipos=("lora",))
    stats = {"eval_loss": 1.0}
    t._avaliar_modelo_mesclado(stats)
    assert not t.trainer.chamadas and "eval_loss_mesclado" not in stats

    t, saida, _ = _pronto_para_avaliar(tmp_path / "falha", falha=True)
    t._avaliar_modelo_mesclado(stats)  # só avisa: o modelo já está salvo
    assert "eval_loss_mesclado" not in stats and not (saida / "metrics_summary.json").exists()
