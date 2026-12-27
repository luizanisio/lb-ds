# -*- coding: utf-8 -*-
"""Custo dos gráficos custo_*: vai até o checkpoint do modelo salvo (avaliado), que é o melhor da
última etapa, e não até o menor eval_loss do treino inteiro. Os rótulos que mostram esse mínimo
avisam que ele pode não ser o do modelo salvo."""
import json
from types import SimpleNamespace

import pytest

from lbds.comparacao import graficos
from lbds.comparacao.graficos import CompararExtracoesGraficos
from lbds.treinamento import avaliar

extrair = CompararExtracoesGraficos._extrair_custo_modelo_salvo


def _aval(step, etapa, loss, loss_global=None):
    """Registros de uma avaliação, como o treino grava: log, evaluate e, se houver, evaluate_global."""
    comum = {"step_global": step, "etapa_index": etapa}
    contadores = {"instancias_acumuladas": step * 16, "tokens_acumulados": step * 1000}
    linhas = [{"event": "log", **comum, **contadores, "eval_loss": loss},
              {"event": "evaluate", **comum, **contadores, "eval_loss": loss}]
    if loss_global is not None:
        linhas.append({"event": "evaluate_global", **comum, "eval_loss_global": loss_global})
    return linhas


def _treino_sem_validacao(step, etapa):
    """Registro de treino de uma etapa sem dataset de validação."""
    return [{"event": "log", "step_global": step, "etapa_index": etapa, "train_loss": 0.1,
             "instancias_acumuladas": step * 16, "tokens_acumulados": step * 1000}]


def _gravar(pasta, avaliacoes, summary=None, subpasta="treinamento"):
    destino = pasta / subpasta if subpasta else pasta
    destino.mkdir(parents=True, exist_ok=True)
    arquivo = destino / "training_metrics.jsonl"
    linhas = [json.dumps(obj) for aval in avaliacoes for obj in aval]
    arquivo.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    if summary is not None:
        (pasta / "metrics_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return str(arquivo)


def test_minimo_global_em_etapa_anterior_nao_e_o_custo(tmp_path):
    """LoRA→FF: a loss sobe na troca de regime e não volta ao mínimo da etapa LoRA."""
    arq = _gravar(tmp_path, [_aval(10, 0, 0.20, 0.21), _aval(20, 0, 0.15, 0.16),
                             _aval(30, 1, 0.19, 0.20), _aval(40, 1, 0.18, 0.19)])
    assert extrair(arq) == {"tokens": 40000, "instancias": 640, "eval_loss": 0.19}


def test_melhor_da_ultima_etapa_antes_do_fim(tmp_path):
    arq = _gravar(tmp_path, [_aval(10, 0, 0.30), _aval(20, 1, 0.17), _aval(30, 1, 0.18)])
    assert extrair(arq) == {"tokens": 20000, "instancias": 320, "eval_loss": 0.17}


def test_selecao_pela_validacao_da_etapa_e_loss_global_no_retorno(tmp_path):
    """Etapa com validação própria: ela escolhe o checkpoint, e o eval_loss retornado é o global."""
    arq = _gravar(tmp_path, [_aval(10, 0, 0.30, 0.30), _aval(20, 1, 0.10, 0.25), _aval(30, 1, 0.11, 0.24)])
    assert extrair(arq) == {"tokens": 20000, "instancias": 320, "eval_loss": 0.25}


@pytest.mark.parametrize("subpasta", ["treinamento", ""])
def test_summary_decide_empate_de_arredondamento(tmp_path, subpasta):
    avals = [_aval(10, 0, 0.30), _aval(20, 0, 0.17), _aval(30, 0, 0.17)]
    assert extrair(_gravar(tmp_path / "sem", avals, subpasta=subpasta))["instancias"] == 320
    arq = _gravar(tmp_path / "com", avals, summary={"best_checkpoint_step": 30}, subpasta=subpasta)
    assert extrair(arq)["instancias"] == 480


@pytest.mark.parametrize("summary", [{}, {"best_checkpoint_step": None}, {"best_checkpoint_step": 999}])
def test_summary_sem_step_util_usa_o_jsonl(tmp_path, summary):
    arq = _gravar(tmp_path, [_aval(10, 0, 0.30), _aval(20, 0, 0.17)], summary=summary)
    assert extrair(arq)["instancias"] == 320


@pytest.mark.parametrize("etapa_interrompida", [_aval(40, 1, 0.25), _treino_sem_validacao(40, 1)])
def test_interrompido_na_ultima_etapa_usa_o_modelo_em_disco(tmp_path, etapa_interrompida):
    """O modelo e o summary só são gravados no fim da etapa: ainda são os da etapa anterior."""
    arq = _gravar(tmp_path, [_aval(10, 0, 0.30), _aval(20, 0, 0.15), _aval(30, 0, 0.16), etapa_interrompida],
                  summary={"best_checkpoint_step": 20})
    assert extrair(arq) == {"tokens": 20000, "instancias": 320, "eval_loss": 0.15}


@pytest.mark.parametrize("summary", [None, {"best_checkpoint_step": None}])
def test_ultima_etapa_sem_validacao_vai_ate_o_ultimo_step(tmp_path, summary):
    avals = [_aval(10, 0, 0.30), _aval(20, 0, 0.15), _treino_sem_validacao(30, 1), _treino_sem_validacao(40, 1)]
    assert extrair(_gravar(tmp_path / "a", avals, summary=summary)) == {
        "tokens": 40000, "instancias": 640, "eval_loss": None}
    # Com avaliação global no fim da etapa, ela é o eval_loss do modelo salvo
    avals.append([{"event": "evaluate_global", "step_global": 40, "etapa_index": 1, "eval_loss_global": 0.2}])
    assert extrair(_gravar(tmp_path / "b", avals, summary=summary)) == {
        "tokens": 40000, "instancias": 640, "eval_loss": 0.2}


def test_etapa_unica_mantem_o_minimo_do_treino(tmp_path):
    arq = _gravar(tmp_path, [_aval(10, 0, 0.30), _aval(20, 0, 0.17), _aval(30, 0, 0.18)])
    assert extrair(arq) == {"tokens": 20000, "instancias": 320, "eval_loss": 0.17}


def test_sem_avaliacao_ou_sem_arquivo(tmp_path):
    arq = _gravar(tmp_path, [[{"event": "log", "step_global": 1, "train_loss": 0.5}]])
    assert extrair(arq) is None
    assert extrair(str(tmp_path / "nao_existe.jsonl")) is None


@pytest.mark.parametrize("lang, rotulo", [("pt", "Menor loss da curva (pode não ser o modelo salvo)"),
                                          ("en", "Lowest loss on the curve (may not be the saved model)")])
def test_legenda_identifica_o_losango_no_idioma_dos_graficos(tmp_path, monkeypatch, lang, rotulo):
    _gravar(tmp_path / "m", [_aval(10, 0, 0.15, 0.16), _aval(20, 1, 0.18, 0.19)])
    series, textos = {}, []

    def _capturar(s, titulo, ylabel, xlabel, arquivo_saida):
        series[arquivo_saida] = s
        textos.extend([titulo, ylabel, xlabel])

    monkeypatch.setattr(graficos.UtilGraficos, "gerar_grafico_linhas", _capturar)
    CompararExtracoesGraficos.gerar_graficos_treinamento(
        {"modelos_comparacao": [{"rotulo": "m", "pasta_treinamento": str(tmp_path / "m")}]},
        str(tmp_path), None, SimpleNamespace(rotulos=["m"]), str(tmp_path), lang=lang)
    assert len(series) == 4  # eval loss da etapa e global, por tokens e por instâncias
    assert all(rotulo in s and "_best_m" in s for s in series.values())
    # Título e eixos seguem o idioma dos gráficos
    esperado = {"pt": {"Eval Loss Global vs Tokens Acumulados", "Eval Loss vs Instâncias Acumuladas"},
                "en": {"Global Eval Loss vs Accumulated Tokens", "Eval Loss vs Accumulated Instances"}}
    assert esperado[lang] <= set(textos)
    assert any("Acumulad" in t for t in textos) is (lang == "pt")


@pytest.mark.parametrize("etapas, fusao, avisa", [(2, False, True), (2, True, False), (1, False, False)])
def test_relatorio_do_treino_avisa_so_no_curriculum_segmentado(tmp_path, monkeypatch, etapas, fusao, avisa):
    """No modo fundido e em etapa única, o menor eval_loss do treino é o do modelo salvo."""
    inicio = [[{"event": "train_begin", "step_offset": i * 10, "etapa_index": i, "etapa_alias": f"e{i}"}]
              for i in range(etapas)]
    _gravar(tmp_path, inicio + [_aval(10, 0, 0.15), _aval(20, etapas - 1, 0.18)])
    monkeypatch.setattr("lbds.core.graficos.UtilGraficos.gerar_grafico_linhas", lambda *a, **k: None)
    cfg = SimpleNamespace(treinamento_dir=str(tmp_path / "treinamento"),
                          modelo=SimpleNamespace(base="b", saida=str(tmp_path)),
                          curriculum_config=SimpleNamespace(fusao=SimpleNamespace(ativo=fusao)))
    linhas = []
    avaliar.gerar_graficos_estatisticos(cfg, silencioso=True, stats_report=linhas)
    texto = "\n".join(linhas)
    assert "Menor eval_loss do treino" in texto and "Melhor Checkpoint" not in texto
    assert ("RESUMO_TREINO.md" in texto) is avisa
