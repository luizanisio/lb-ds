# -*- coding: utf-8 -*-
"""
Autor: Luiz Anísio
Fonte: https://github.com/luizanisio/lb-ds

Retomada do treino: de que checkpoint continuar e de que etapa é o modelo salvo.

O nome da pasta ``checkpoint-NNNNN`` tem o step do treino inteiro; o ``global_step`` do
``trainer_state.json`` é só o da etapa. O Trainer do HF lê o segundo: um checkpoint de outra etapa do
curriculum faria a etapa atual começar adiantada, ou nem rodar. Por isso cada checkpoint leva um
``etapa.json`` que diz a que etapa ele pertence.

Arquivos:
    <checkpoint>/etapa.json      etapa do checkpoint; é o último arquivo gravado, e a existência dele
                                 indica checkpoint completo
    <saida>/modelo_salvo.json    etapa que gravou o modelo da pasta de saída e se a gravação terminou
    <saida>/chkpt/recusados/     checkpoints que não servem para a retomada e ocupavam o nome de
                                 checkpoints que a etapa ainda vai gravar

Sem dependência do stack de treino.
"""
import glob
import json
import os
import re
import time
import uuid
import zipfile
from datetime import datetime
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

ARQ_ETAPA = "etapa.json"
ARQ_MODELO_SALVO = "modelo_salvo.json"
ARQ_ESTADO_HF = "trainer_state.json"
PASTA_RECUSADOS = "recusados"

# Estados de modelo_salvo.json
GRAVANDO = "gravando"  # gravação começou e não terminou
PARCIAL = "parcial"    # adaptador gravado, falta o merge que encerra a etapa
COMPLETO = "completo"


def gravar_json(caminho: str, dados: Dict[str, Any]) -> None:
    """Grava o JSON de forma atômica: ou o arquivo inteiro, ou o que já havia."""
    tmp = caminho + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, caminho)


def _ler_json(caminho: str) -> Optional[Dict[str, Any]]:
    """Conteúdo do arquivo; ``None`` se não existe; ``{}`` se está ilegível."""
    try:
        with open(caminho, encoding="utf-8") as f:
            dados = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    return dados if isinstance(dados, dict) else {}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

class Escolha(NamedTuple):
    """Resultado de ``escolher_checkpoint``."""
    step: int                                # step do nome da pasta (treino inteiro); 0 se nenhum serve
    caminho: Optional[str]
    detalhe: str                             # por que foi aceito
    recusados: List[Tuple[int, str, str]]    # (step, caminho, motivo), do mais novo para o mais antigo


def nome_checkpoint(step: int, padding: int = 5) -> str:
    return f"checkpoint-{step:0{padding}d}"


def listar_checkpoints(pasta: str) -> List[Tuple[int, str]]:
    """(step do nome, caminho) das pastas ``checkpoint-N``, em ordem crescente."""
    if not os.path.isdir(pasta):
        return []
    itens = [(int(m.group(1)), os.path.join(pasta, d)) for d in os.listdir(pasta)
             if (m := re.fullmatch(r"checkpoint-(\d+)", d)) and os.path.isdir(os.path.join(pasta, d))]
    return sorted(itens)


def marcar_etapa(caminho: str, etapa: Dict[str, Any], step_etapa: int, offset: int) -> None:
    """Grava o ``etapa.json`` do checkpoint. Tem de ser o último arquivo gravado nele."""
    from lbds import __version__
    gravar_json(os.path.join(caminho, ARQ_ETAPA), {
        **etapa, "step_etapa": step_etapa, "step_global": offset + step_etapa, "step_offset": offset,
        "lbds": __version__})


def _safetensors_inteiro(arquivo: str) -> bool:
    """O tamanho do arquivo confere com o cabeçalho (não foi cortado no meio da gravação)."""
    try:
        with open(arquivo, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            tamanho = os.path.getsize(arquivo)
            if not 0 < n <= tamanho - 8:
                return False
            cabecalho = json.loads(f.read(n))
        fim = max((t["data_offsets"][1] for nome, t in cabecalho.items() if nome != "__metadata__"), default=0)
        return tamanho == 8 + n + fim
    except (OSError, ValueError, KeyError, TypeError):
        return False


def conferir_checkpoint(caminho: str) -> Tuple[Dict[str, Any], str]:
    """Lê o ``trainer_state.json`` e confere se os arquivos do checkpoint estão inteiros.

    Returns:
        (estado do Trainer, problema): problema é "" se o checkpoint pode ser carregado
    """
    estado = _ler_json(os.path.join(caminho, ARQ_ESTADO_HF))
    if estado is None:
        return {}, f"incompleto (sem {ARQ_ESTADO_HF})"
    if not isinstance(estado.get("global_step"), int) or estado["global_step"] <= 0:
        return {}, f"{ARQ_ESTADO_HF} ilegível ou sem global_step"

    pesos = [a for padrao in ("adapter_model.*", "model*.safetensors", "pytorch_model*.bin")
             for a in glob.glob(os.path.join(glob.escape(caminho), padrao)) if a.endswith((".safetensors", ".bin"))]
    if not pesos:
        return estado, "incompleto (sem os pesos)"
    for indice in glob.glob(os.path.join(glob.escape(caminho), "*.index.json")):
        partes = (_ler_json(indice) or {}).get("weight_map")
        if not partes or any(not os.path.isfile(os.path.join(caminho, p)) for p in set(partes.values())):
            return estado, "incompleto (faltam partes dos pesos)"
    for arq in sorted(os.listdir(caminho)):
        completo = os.path.join(caminho, arq)
        if arq.endswith(".safetensors"):
            inteiro = _safetensors_inteiro(completo)
        elif arq.endswith((".pt", ".pth", ".bin")):
            inteiro = zipfile.is_zipfile(completo)  # formato do torch.save; o índice fica no fim do arquivo
        else:
            continue
        if not inteiro:
            return estado, f"{arq} incompleto ou ilegível"
    return estado, ""


def _motivo_recusa(step: int, caminho: str, etapa: Dict[str, Any], offsets: Iterable[int]) -> Tuple[str, str]:
    """(motivo da recusa, detalhe do aceite): um dos dois é ""."""
    registro = _ler_json(os.path.join(caminho, ARQ_ETAPA))
    if registro is not None:
        if not isinstance(registro.get("etapa_index"), int):
            return f"{ARQ_ETAPA} ilegível", ""
        if registro["etapa_index"] != etapa["etapa_index"]:
            return (f"é da etapa {registro['etapa_index'] + 1} ('{registro.get('alias')}'), "
                    f"e não da {etapa['etapa_index'] + 1} ('{etapa['alias']}')"), ""
        for chave, nome in (("tipo", "tipo"), ("fusao", "modo fusão")):
            if registro.get(chave) != etapa.get(chave):
                return f"{nome} da etapa mudou: {registro.get(chave)} → {etapa.get(chave)}", ""
    estado, problema = conferir_checkpoint(caminho)
    if problema:
        return problema, ""
    global_step = estado["global_step"]
    if registro is not None:
        if registro.get("step_etapa") != global_step:
            return f"{ARQ_ETAPA} (step {registro.get('step_etapa')}) e {ARQ_ESTADO_HF} ({global_step}) divergem", ""
        detalhe = f"step {global_step} da etapa '{etapa['alias']}'"
        if registro.get("alias") != etapa["alias"]:
            detalhe += f", gravado com o alias '{registro.get('alias')}'"
        return "", detalhe
    # Gravado até a 0.3.0, sem etapa.json: é da etapa se o nome for o início dela mais o global_step
    if any(step > o and step == o + global_step for o in offsets):
        return "", f"step {global_step} da etapa '{etapa['alias']}', sem {ARQ_ETAPA} (gravado até a 0.3.0)"
    return (f"sem {ARQ_ETAPA}, e o step {step} não é o step {global_step} de uma etapa que começa em "
            f"{' ou '.join(map(str, sorted(offsets)))}: é de outra etapa"), ""


def escolher_checkpoint(pasta: str, etapa: Dict[str, Any], offsets: Iterable[int], step_mesclado: int = 0) -> Escolha:
    """Checkpoint mais recente da etapa que pode ser retomado.

    Args:
        pasta: pasta ``chkpt``
        etapa: ``etapa_index``, ``alias``, ``tipo`` e ``fusao`` da etapa atual
        offsets: steps do treino em que a etapa começou (mais de um, se ela foi estendida com mais
            épocas depois de concluída); só usados em checkpoints sem ``etapa.json``
        step_mesclado: checkpoints até este step são de um LoRA que já está nos pesos salvos;
            retomar deles aplicaria o adaptador em dobro
    """
    offsets = set(offsets)
    recusados = []
    for step, caminho in reversed(listar_checkpoints(pasta)):
        if step <= step_mesclado:
            recusados.append((step, caminho, "o LoRA dele já está nos pesos do modelo salvo"))
            continue
        motivo, detalhe = _motivo_recusa(step, caminho, etapa, offsets)
        if not motivo:
            return Escolha(step, caminho, detalhe, recusados)
        recusados.append((step, caminho, motivo))
    return Escolha(0, None, "", recusados)


def offset_do_checkpoint(caminho: str) -> int:
    """Step do treino em que começou a etapa do checkpoint: step do nome menos o ``global_step``."""
    estado, _ = conferir_checkpoint(caminho)
    return int(os.path.basename(caminho).split("-")[1]) - estado["global_step"]


def descartar_checkpoint(caminho: str) -> str:
    """Move o checkpoint para ``recusados/`` (não apaga) e devolve o novo caminho."""
    destino = os.path.join(os.path.dirname(caminho), PASTA_RECUSADOS, os.path.basename(caminho))
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    if os.path.exists(destino):
        destino += f"-{time.time_ns()}"
    os.rename(caminho, destino)
    return destino


# ---------------------------------------------------------------------------
# Melhor checkpoint
# ---------------------------------------------------------------------------

def localizar_melhor(caminho: str, estado: Dict[str, Any]) -> Optional[str]:
    """Pasta do melhor checkpoint registrado no ``trainer_state.json`` de ``caminho``, ou ``None``.

    O HF registra o nome que a pasta tinha antes da renomeação (step da etapa). O nome atual é o
    step da etapa mais o offset, que sai do próprio checkpoint: step do nome menos ``global_step``.
    """
    registrado = os.path.basename(str(estado.get("best_model_checkpoint") or "").rstrip("/\\"))
    if not registrado:
        return None
    pasta = os.path.dirname(caminho)
    melhor_step = estado.get("best_global_step")
    m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(caminho))
    candidatos = [registrado]
    if melhor_step and m:
        candidatos.insert(0, nome_checkpoint(int(m.group(1)) - estado["global_step"] + melhor_step))
    for nome in candidatos:
        candidato = os.path.join(pasta, nome)
        do_candidato, problema = conferir_checkpoint(candidato)
        if not problema and melhor_step in (None, do_candidato["global_step"]):
            return candidato
    return None


def corrigir_melhor(caminho: str, etapa: Dict[str, Any], offsets: Iterable[int]) -> str:
    """Acerta ``best_model_checkpoint`` no ``trainer_state.json`` de um checkpoint a ser retomado.

    Se o melhor não está mais no disco, passa a ser o de menor eval_loss entre os que restam da
    etapa. Sem isso o HF manteria o loss do que sumiu como referência e, sem melhora, ficaria com o
    modelo do último step.

    Returns:
        Mensagem para o log ("" se não havia o que corrigir)
    """
    estado, _ = conferir_checkpoint(caminho)
    registrado = estado.get("best_model_checkpoint")
    if not registrado:
        return ""
    melhor = localizar_melhor(caminho, estado)
    if melhor == registrado:
        return ""
    if melhor:
        mensagem = f"melhor checkpoint até aqui: {os.path.basename(melhor)} (registrado como {registrado})"
    else:
        losses = {h["step"]: h["eval_loss"] for h in estado.get("log_history", []) if h.get("eval_loss") is not None}
        restantes = []
        for step, candidato in listar_checkpoints(os.path.dirname(caminho)):
            if not _motivo_recusa(step, candidato, etapa, offsets)[0]:
                step_etapa = conferir_checkpoint(candidato)[0]["global_step"]
                if step_etapa <= estado["global_step"] and step_etapa in losses:
                    restantes.append((losses[step_etapa], step_etapa, candidato))
        loss, step_etapa, melhor = min(restantes, default=(None, None, None))
        estado["best_metric"], estado["best_global_step"] = loss, step_etapa
        mensagem = (f"o melhor checkpoint registrado ({registrado}) não está mais no disco; a escolha segue "
                    + (f"a partir de {os.path.basename(melhor)} (eval_loss {loss:.4f})" if melhor
                       else "só com os checkpoints desta retomada em diante"))
    estado["best_model_checkpoint"] = melhor
    gravar_json(os.path.join(caminho, ARQ_ESTADO_HF), estado)
    return mensagem


# ---------------------------------------------------------------------------
# Modelo salvo na pasta de saída
# ---------------------------------------------------------------------------

def registrar_modelo(saida: str, estado: str, id_gravacao: str = "", **campos) -> str:
    """Grava ``modelo_salvo.json`` e devolve o id da gravação (novo, se não informado)."""
    from lbds import __version__
    id_gravacao = id_gravacao or uuid.uuid4().hex
    gravar_json(os.path.join(saida, ARQ_MODELO_SALVO), {
        "id": id_gravacao, "estado": estado, **campos, "gravado_em": datetime.now().isoformat(), "lbds": __version__})
    return id_gravacao


def ler_modelo(saida: str, arq_lora_mesclado: str) -> Dict[str, Any]:
    """Registro do modelo salvo (``{}`` se não há).

    Um merge concluído encerra a gravação mesmo que o processo tenha caído antes de atualizar
    ``modelo_salvo.json``: os dois arquivos têm o mesmo id.
    """
    registro = _ler_json(os.path.join(saida, ARQ_MODELO_SALVO)) or {}
    if registro.get("estado") == GRAVANDO:
        merge = _ler_json(os.path.join(saida, arq_lora_mesclado)) or {}
        if merge.get("concluido") is True and merge.get("gravacao_id") == registro.get("id"):
            registro["estado"] = COMPLETO
    return registro


def modelo_e_anterior_a_etapa(saida: str, offset: int, inicio_etapa: Optional[float], grava_checkpoints: bool) -> bool:
    """Treinos iniciados até a 0.3.0, sem ``modelo_salvo.json``: o modelo salvo é o de antes da etapa?

    Só devolve True com alguma evidência de que a etapa que começou em ``offset`` ainda não gravou o
    modelo dela; na dúvida, False.
    """
    pesos = [a for a in glob.glob(os.path.join(glob.escape(saida), "*"))
             if a.endswith(".safetensors") or re.fullmatch(r"(pytorch|adapter)_model.*\.bin", os.path.basename(a))]
    data_pesos = max(map(os.path.getmtime, pesos), default=0)
    if inicio_etapa and data_pesos < inicio_etapa:
        return True
    # Pesos mais novos que a etapa: gravados por ela, ou a pasta foi copiada de outro lugar
    arq_resumo = os.path.join(saida, "metrics_summary.json")
    resumo = _ler_json(arq_resumo) or {}
    offset_resumo, steps_resumo = resumo.get("step_offset"), resumo.get("global_step") or 0
    if offset_resumo is not None and offset_resumo == offset:
        return False  # o último modelo salvo é o da própria etapa
    # O último step sempre grava checkpoint: sem nenhum, a etapa não chegou ao fim
    if grava_checkpoints and not any(s > offset for s, _ in listar_checkpoints(os.path.join(saida, "chkpt"))):
        return True
    return (offset_resumo is not None and offset_resumo + steps_resumo == offset
            and os.path.getmtime(arq_resumo) >= data_pesos)
