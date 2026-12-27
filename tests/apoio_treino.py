# -*- coding: utf-8 -*-
"""Treinos reais e curtos do ``LLMsTrainer`` com um Qwen2 minúsculo, criado localmente (sem download).

Usado pelos testes de retomada: a queda do processo é simulada por ``Queda``, que não é ``Exception``
e por isso atravessa o treino sem passar pelos tratamentos de erro, como um ``kill``.
"""
import contextlib
import json
from pathlib import Path

import yaml

PALAVRAS = [f"p{i}" for i in range(40)]
CHAT = ("{% for m in messages %}<|im_start|>{{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant {% endif %}")
STEPS_POR_EPOCA = 6  # 12 exemplos de treino, batch 2


class Queda(BaseException):
    """Interrupção do processo."""


def criar_base(raiz: Path) -> None:
    """Modelo, tokenizer, textos e divisão em ``raiz``."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    especiais = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "user", "assistant", "system"]
    vocab = {p: i for i, p in enumerate(especiais + PALAVRAS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>",
                                  chat_template=CHAT, model_max_length=512)
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
                      eos_token_id=3, pad_token_id=0, bos_token_id=None)
    Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(raiz / "base")
    tok.save_pretrained(raiz / "base")

    linhas = ["id_arquivo,alvo,token_total"]
    for pasta in ("textos", "gold"):
        (raiz / pasta).mkdir()
    for i in range(16):
        (raiz / "textos" / f"d{i}.txt").write_text(" ".join(PALAVRAS[(i + k) % 40] for k in range(6)))
        (raiz / "gold" / f"d{i}.txt").write_text(" ".join(PALAVRAS[(i + k + 6) % 40] for k in range(4)))
        linhas.append(f"d{i},{'treino' if i < 12 else 'validacao'},20")
    (raiz / "prompt.txt").write_text("<<TEXTO>>")
    (raiz / "divisao.csv").write_text("\n".join(linhas) + "\n")


def escrever_yaml(raiz: Path, pasta: Path, etapas, fusao=None, **treinamento) -> str:
    """YAML de um treino em ``pasta``; ``etapas`` são pares (tipo, épocas) ou dicts."""
    pasta.mkdir(parents=True, exist_ok=True)
    divisao = []
    for i, etapa in enumerate(etapas):
        if not isinstance(etapa, dict):
            etapa = {"tipo": etapa[0], "pace_epochs": etapa[1]}
        if fusao:
            etapa.pop("tipo", None)
        divisao.append({"arquivo": str(raiz / "divisao.csv"), "alias": f"e{i}", **etapa})
    cfg = {
        "curriculum": {
            "predicao": {"pasta": str(pasta / "predicoes")},
            "saida": {"pasta": str(raiz / "gold"), "mascara": "*.txt", "formato": "texto"},
            "entrada": {"pasta": str(raiz / "textos"), "mascara": "*.txt",
                        "prompt_template": str(raiz / "prompt.txt"), "tag_texto": "<<TEXTO>>"},
            "divisao": divisao,
            "validacao": {"exigir_json_valido": False, "exigir_ids_pareados": True},
        },
        "modelo": {"base": str(raiz / "base"), "saida": str(pasta / "modelo")},
        "treinamento": {
            "eval_steps": 2, "batch_size": 2, "grad_batch_size": 1, "max_seq_length": 64, "learning_rate": 0.01,
            "warmup_steps": 0, "nbits": 16, "optim": "adamw_torch", "train_on_responses_only": False,
            "flash_attention_2": False, "liger_kernel": False, "save_checkpoints_qtd": 0, **treinamento},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj", "down_proj"]},
    }
    if fusao:
        cfg["curriculum"]["fusao"] = fusao
    arquivo = pasta / "treino.yaml"
    arquivo.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    return str(arquivo)


class _DerrubarNoStep:
    def __new__(cls, step):
        from transformers import TrainerCallback

        class Derruba(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step >= step:
                    raise Queda(f"step {state.global_step}")
        return Derruba()


def treinar(arq_yaml: str, etapa_queda=None, step_queda=1, preparar=None):
    """Um processo de treino: carrega e treina. Com ``etapa_queda``, cai no ``step_queda`` dessa etapa.

    ``preparar(trainer)`` permite alterar o ``LLMsTrainer`` antes do treino. Devolve o ``LLMsTrainer`` e
    a lista de execuções do Trainer do HF: etapa, steps treinados de fato e o ``global_step`` inicial.
    """
    from transformers import TrainerCallback

    from lbds.treinamento.trainer import LLMsTrainer

    t = LLMsTrainer(arq_yaml)
    execucoes = []

    class Conta(TrainerCallback):
        def __init__(self, etapa):
            self.reg = {"etapa": etapa, "inicio": None, "steps": 0}

        def on_train_begin(self, args, state, control, **kwargs):
            self.reg["inicio"] = state.global_step
            execucoes.append(self.reg)

        def on_step_end(self, args, state, control, **kwargs):
            self.reg["steps"] += 1

    original = t._build_trainer

    def construir(*args, **kwargs):
        trainer = original(*args, **kwargs)
        etapa = kwargs.get("etapa_index", 0)
        trainer.add_callback(Conta(etapa))
        if etapa == etapa_queda:
            trainer.add_callback(_DerrubarNoStep(step_queda))
        return trainer

    t._build_trainer = construir
    if preparar:
        preparar(t)
    with contextlib.suppress(Queda):
        t.train()
    return t, execucoes


def checkpoints(pasta: Path):
    return sorted(p.name for p in (Path(pasta) / "modelo" / "chkpt").glob("checkpoint-*"))


def estado(pasta: Path) -> dict:
    return json.loads((Path(pasta) / "modelo" / "curriculum_state.json").read_text())


def tensores(pasta: Path) -> dict:
    """Pesos (completos e do adaptador) de uma pasta de modelo ou checkpoint."""
    from safetensors.torch import load_file
    return {f"{arq.name}:{nome}": t for arq in sorted(Path(pasta).glob("*.safetensors"))
            for nome, t in load_file(arq).items()}


def iguais(a: dict, b: dict) -> bool:
    import torch
    return a.keys() == b.keys() and len(a) > 0 and all(torch.equal(a[k], b[k]) for k in a)


def como_na_030(pasta: Path) -> None:
    """Deixa a pasta como a 0.3.0 a gravaria: sem os registros novos e com o melhor checkpoint
    apontando para o nome anterior à renomeação."""
    modelo = Path(pasta) / "modelo"
    for arq in [modelo / "modelo_salvo.json", *modelo.glob("chkpt/checkpoint-*/etapa.json")]:
        arq.unlink(missing_ok=True)
    arq = modelo / "curriculum_state.json"
    arq.write_text(json.dumps({k: v for k, v in json.loads(arq.read_text()).items()
                               if k not in ("modelo_inicial", "epocas_alvo")}))
    for arq in modelo.glob("chkpt/checkpoint-*/trainer_state.json"):
        dados = json.loads(arq.read_text())
        if dados.get("best_global_step") == dados["global_step"]:
            dados["best_model_checkpoint"] = str(arq.parent.parent / f"checkpoint-{dados['global_step']}")
            arq.write_text(json.dumps(dados))
