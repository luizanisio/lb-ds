# -*- coding: utf-8 -*-
"""lbds-ambiente — verifica se o ambiente tem o que o lb-ds precisa e orienta a correção.

Seções:
  1. Python e lb-ds (versão, origem da instalação)
  2. Pacotes: dependências da base e dos extras, lidas do ``pyproject.toml``
     (versão instalada × mínima × testada e teste de import)
  3. GPU: nvidia-smi e torch/CUDA (quando o torch estiver instalado)
  4. Variáveis de ambiente: presença (no ambiente ou no .env), **nunca os valores**

Robustez: o verificador usa só a biblioteca padrão, testa cada import em um
subprocesso com tempo limite e isola cada seção — um pacote quebrado vira uma
linha de erro no relatório, não uma falha do verificador.

Uso:
    lbds-ambiente                      # base + estado dos extras
    lbds-ambiente --extras bert        # exige também o extra [bert]
    lbds-ambiente --extras treino      # perfil de treino (lbds-treinar, lbds-predizer)
    lbds-ambiente --extras todos --json # todos os extras de uso (sem o [dev])
    lbds-ambiente --constraints restricoes.txt   # grava as versões testadas para o pip -c
    python -m lbds ambiente

Código de saída: 0 = ok; 1 = problema na base; 2 = problema em extra exigido.
"""
import argparse
import importlib.metadata as metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from lbds import __version__
from lbds import ambiente_config as CFG
from lbds._env import ler_env, localizar_env

DISTRIBUICAO = "lb-ds"
RE_REQUISITO = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*([^;]*?)\s*(?:;\s*(.*))?$")
RE_EXTRA = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
RE_CLAUSULA = re.compile(r"^\s*(~=|===|==|!=|<=|>=|<|>)\s*(\S+)\s*$")


# =============================================================================
# Requisitos (pyproject.toml / metadados do pacote)
# =============================================================================

def normalizar(nome: str) -> str:
    return re.sub(r"[-_.]+", "-", nome).lower()


def parse_requisito(texto: str):
    """'pandas>=2.0; extra == "bert"' -> {'nome', 'spec', 'grupo', 'extras'} (None se inválido)."""
    m = RE_REQUISITO.match(texto or "")
    if not m:
        return None
    nome, extras, spec, marcador = m.groups()
    extra = RE_EXTRA.search(marcador or "")
    return {
        "nome": normalizar(nome),
        "spec": (spec or "").strip(),
        "grupo": extra.group(1) if extra else "base",
        "extras": [e.strip() for e in (extras or "").strip("[]").split(",") if e.strip()],
    }


def _strings_entre_aspas(texto: str):
    return re.findall(r'"([^"]*)"', texto)


def _ler_pyproject(caminho: Path):
    """(lista de requisitos com marcador de extra, requires-python) a partir do pyproject.toml."""
    texto = caminho.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
        projeto = tomllib.loads(texto)["project"]
        requisitos = list(projeto.get("dependencies", []))
        for extra, lista in projeto.get("optional-dependencies", {}).items():
            requisitos += [f'{r}; extra == "{extra}"' for r in lista]
        return requisitos, projeto.get("requires-python")
    except ModuleNotFoundError:
        pass
    # Python 3.10: leitura mínima das chaves usadas pelo lb-ds
    requires_python = re.search(r'^requires-python\s*=\s*"([^"]+)"', texto, re.M)
    requisitos = []
    bloco = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", texto, re.M | re.S)
    if bloco:
        requisitos += _strings_entre_aspas(bloco.group(1))
    secao = re.search(r"^\[project\.optional-dependencies\]\s*$(.*?)(?=^\[|\Z)", texto, re.M | re.S)
    if secao:
        atual, acumulado = None, ""
        for linha in secao.group(1).splitlines():
            sem_comentario = linha.split("#", 1)[0]
            m = re.match(r"^\s*([A-Za-z0-9_-]+)\s*=\s*(.*)$", sem_comentario)
            if m and atual is None:
                atual, acumulado = m.group(1), m.group(2)
            elif atual is not None:
                acumulado += sem_comentario
            if atual is not None:
                sem_aspas = re.sub(r'"[^"]*"', "", acumulado)
                if sem_aspas.count("[") and sem_aspas.count("[") == sem_aspas.count("]"):
                    requisitos += [f'{r}; extra == "{atual}"' for r in _strings_entre_aspas(acumulado)]
                    atual, acumulado = None, ""
    return requisitos, requires_python.group(1) if requires_python else None


def _pyproject_do_codigo_fonte():
    caminho = Path(__file__).resolve().parents[2] / "pyproject.toml"
    return caminho if caminho.is_file() else None


def carregar_requisitos():
    """Lê os requisitos; prefere o pyproject do código-fonte (editável/clone) aos metadados."""
    avisos = []
    metadados, requires_metadados = None, None
    try:
        metadados = metadata.requires(DISTRIBUICAO) or []
        requires_metadados = metadata.metadata(DISTRIBUICAO).get("Requires-Python")
    except metadata.PackageNotFoundError:
        pass
    except Exception as e:  # metadados corrompidos
        avisos.append(f"metadados do lb-ds ilegíveis: {e}")

    fonte, requisitos, requires_python = None, None, None
    pyproject = _pyproject_do_codigo_fonte()
    if pyproject:
        try:
            requisitos, requires_python = _ler_pyproject(pyproject)
            fonte = f"pyproject.toml ({pyproject})"
        except Exception as e:
            avisos.append(f"não foi possível ler {pyproject}: {e}")
    if requisitos is None and metadados is not None:
        requisitos, requires_python = metadados, requires_metadados
        fonte = "metadados do pacote instalado"
    if requisitos is None:
        return None, None, None, avisos + ["requisitos do lb-ds não encontrados (pacote não instalado e pyproject ausente)"]

    if pyproject and metadados is not None:
        de_fonte = {(r["nome"], r["spec"], r["grupo"]) for r in map(parse_requisito, requisitos) if r}
        de_meta = {(r["nome"], r["spec"], r["grupo"]) for r in map(parse_requisito, metadados) if r}
        if de_fonte != de_meta:
            avisos.append("os metadados instalados diferem do pyproject.toml: reinstale (pip install -e .)")
    return requisitos, requires_python, fonte, avisos


def agrupar(requisitos):
    """{grupo: {nome: spec}}, expandindo extras que referenciam o próprio lb-ds (ex.: completo)."""
    grupos = {}
    for texto in requisitos:
        r = parse_requisito(texto)
        if not r:
            continue
        if r["nome"] == normalizar(DISTRIBUICAO):
            grupos.setdefault(r["grupo"], {})["__inclui__"] = r["extras"]
            continue
        grupos.setdefault(r["grupo"], {})[r["nome"]] = r["spec"]
    for grupo, pacotes in list(grupos.items()):
        for incluido in pacotes.pop("__inclui__", []):
            for nome, spec in grupos.get(incluido, {}).items():
                if nome != "__inclui__":
                    pacotes.setdefault(nome, spec)
    for extra, implicitos in CFG.PACOTES_IMPLICITOS.items():
        for nome in implicitos:
            grupos.setdefault(extra, {}).setdefault(normalizar(nome), "")
    for extra, recomendados in CFG.PACOTES_RECOMENDADOS.items():
        for nome in recomendados:
            grupos.setdefault(extra, {}).setdefault(normalizar(nome), "")
    return grupos


# =============================================================================
# Versões
# =============================================================================

def _tupla(versao: str):
    m = re.match(r"\d+(?:\.\d+)*", versao or "")
    return tuple(int(x) for x in m.group(0).split(".")) if m else ()


def _comparar(a, b):
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def satisfaz(instalada: str, spec: str):
    """True/False se a versão atende à especificação; None se não for possível avaliar."""
    if not spec:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        return Version(instalada) in SpecifierSet(spec, prereleases=True)
    except Exception:
        pass
    v = _tupla(instalada)
    if not v:
        return None
    for clausula in spec.split(","):
        m = RE_CLAUSULA.match(clausula)
        if not m:
            return None
        op, alvo = m.groups()
        if alvo.endswith(".*"):
            prefixo = _tupla(alvo[:-2])
            igual = v[:len(prefixo)] == prefixo
            if (op == "==" and not igual) or (op == "!=" and igual):
                return False
            continue
        c = _comparar(v, _tupla(alvo))
        ok = {"==": c == 0, "===": c == 0, "!=": c != 0, ">=": c >= 0, "<=": c <= 0,
              ">": c > 0, "<": c < 0,
              "~=": c >= 0 and v[:max(len(_tupla(alvo)) - 1, 1)] == _tupla(alvo)[:max(len(_tupla(alvo)) - 1, 1)]}[op]
        if not ok:
            return False
    return True


def versao_instalada(nome: str):
    try:
        return metadata.version(nome)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


# =============================================================================
# Testes de import (subprocesso com tempo limite)
# =============================================================================

def testar_import(modulo: str, timeout: int):
    codigo = ("import importlib, time; t = time.time(); "
              f"importlib.import_module({modulo!r}); print(round(time.time() - t, 2))")
    try:
        r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True,
                           timeout=timeout, env={**os.environ, "PYTHONWARNINGS": "ignore"})
    except subprocess.TimeoutExpired:
        return False, f"import excedeu {timeout}s"
    except Exception as e:
        return False, f"falha ao testar: {e}"
    if r.returncode == 0:
        linhas = r.stdout.strip().splitlines()
        return True, (f"import em {linhas[-1]}s" if linhas else "importa")
    erro = [l for l in r.stderr.strip().splitlines() if l.strip()]
    return False, (erro[-1][:200] if erro else f"código de saída {r.returncode}")


def verificar_pacotes(grupos: dict, exigidos: set, importar: bool):
    resultados = []
    for grupo in ["base"] + sorted(g for g in grupos if g != "base"):
        if grupo == "completo":
            continue
        exigido = grupo in exigidos
        for nome, spec in sorted(grupos[grupo].items()):
            # recomendado: a falta ou falha vira aviso, nunca erro (não muda o código de saída)
            recomendado = nome in CFG.PACOTES_RECOMENDADOS.get(grupo, ())
            falha = "aviso" if recomendado else "erro"
            item = {"grupo": grupo, "pacote": nome,
                    "requisito": spec or ("(recomendado)" if recomendado else "(qualquer)"),
                    "testada": CFG.VERSOES_TESTADAS.get(nome, ""), "exigido": exigido,
                    "recomendado": recomendado}
            try:
                instalada = versao_instalada(nome)
                item["instalada"] = instalada
                if instalada is None:
                    item.update(status=falha if exigido else "ausente", detalhe="não instalado")
                else:
                    ok = satisfaz(instalada, spec)
                    if ok is False:
                        item.update(status=falha if exigido else "aviso",
                                    detalhe=f"versão {instalada} não atende {spec}")
                    else:
                        item.update(status="ok" if ok else "aviso",
                                    detalhe="" if ok else "não foi possível comparar a versão")
                        if importar and exigido:
                            modulo = CFG.NOMES_IMPORT.get(nome, nome.replace("-", "_"))
                            pesado = modulo in CFG.IMPORTS_PESADOS
                            importou, msg = testar_import(
                                modulo, CFG.TIMEOUT_IMPORT_PESADO if pesado else CFG.TIMEOUT_IMPORT)
                            item["import"] = msg
                            if not importou:
                                item.update(status=falha, detalhe=f"instalado, mas o import falha: {msg}")
                        testada = item["testada"]
                        if testada and item["status"] == "ok" and _tupla(instalada)[:2] != _tupla(testada)[:2]:
                            item["nota"] = f"validado com {testada}"
            except Exception as e:  # nunca interromper o relatório
                item.update(status=falha if exigido else "aviso", detalhe=f"falha na verificação: {e}")
            if nome in CFG.DICAS and (item.get("status") == "erro"
                                      or (recomendado and exigido and item.get("status") == "aviso")):
                item["dica"] = CFG.DICAS[nome]
            resultados.append(item)
    return resultados


# =============================================================================
# GPU e variáveis de ambiente
# =============================================================================

def verificar_gpu():
    info = {"nvidia_smi": None, "torch": None}
    try:
        exe = shutil.which("nvidia-smi")
        if exe:
            r = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            info["nvidia_smi"] = ([l.strip() for l in r.stdout.splitlines() if l.strip()]
                                  if r.returncode == 0 else f"erro: {r.stderr.strip()[:150]}")
        else:
            info["nvidia_smi"] = "não encontrado"
    except Exception as e:
        info["nvidia_smi"] = f"erro: {e}"
    try:
        if importlib.util.find_spec("torch") is None:
            info["torch"] = "não instalado"
            return info
    except Exception as e:
        info["torch"] = f"erro ao localizar: {e}"
        return info
    codigo = ("import json, torch; ok = torch.cuda.is_available(); "
              "props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())] if ok else []; "
              "b = torch.backends.cuda; "
              "sdpa = {'flash': b.flash_sdp_enabled(), 'mem_efficient': b.mem_efficient_sdp_enabled(), "
              "'math': b.math_sdp_enabled()} if ok else {}; "
              "print(json.dumps({'versao': torch.__version__, 'cuda': torch.version.cuda, 'disponivel': ok, "
              "'gpus': [p.name for p in props], "
              "'memoria_gb': [round(p.total_memory / 1024**3, 1) for p in props], "
              "'compute': [f'{p.major}.{p.minor}' for p in props], 'sdpa': sdpa}))")
    try:
        r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True,
                           timeout=CFG.TIMEOUT_IMPORT_PESADO, env={**os.environ, "PYTHONWARNINGS": "ignore"})
        if r.returncode == 0 and r.stdout.strip():
            info["torch"] = json.loads(r.stdout.strip().splitlines()[-1])
        else:
            erro = [l for l in r.stderr.strip().splitlines() if l.strip()]
            info["torch"] = f"import falha: {erro[-1][:200] if erro else r.returncode}"
    except subprocess.TimeoutExpired:
        info["torch"] = f"import excedeu {CFG.TIMEOUT_IMPORT_PESADO}s"
    except Exception as e:
        info["torch"] = f"erro: {e}"
    return info


def verificar_variaveis(env_file=None, pasta_yaml=None):
    """Presença das variáveis (no ambiente e/ou no .env). Os valores nunca saem desta função."""
    avisos = []
    arquivo = localizar_env(arquivo=env_file or ".env", pasta_yaml=pasta_yaml, avisar=avisos.append)
    do_env = ler_env(arquivo) if arquivo else {}
    grupos = []
    for titulo, itens in CFG.VARIAVEIS:
        linhas = []
        for nome, descricao, eh_pasta in itens:
            no_ambiente = bool(os.environ.get(nome, "").strip())
            no_arquivo = bool(str(do_env.get(nome, "")).strip())
            # o .env sobrescreve o ambiente (override=True)
            origem = ".env" if no_arquivo else ("ambiente" if no_ambiente else None)
            linha = {"variavel": nome, "descricao": descricao, "definida": origem is not None, "origem": origem}
            if eh_pasta and origem:
                valor = do_env.get(nome) if no_arquivo else os.environ.get(nome)
                linha["pasta_existe"] = os.path.isdir(os.path.expanduser(valor or ""))
            linhas.append(linha)
        grupos.append({"grupo": titulo, "variaveis": linhas})
    return {"arquivo_env": arquivo, "avisos": avisos, "grupos": grupos}


# =============================================================================
# Relatório
# =============================================================================

SIMBOLO = {"ok": "✓", "aviso": "⚠", "erro": "✗", "ausente": "—"}


def _instalacao_lbds():
    info = {"versao": __version__, "local": str(Path(__file__).resolve().parent), "modo": "código-fonte (não instalado)"}
    try:
        dist = metadata.distribution(DISTRIBUICAO)
        direto = json.loads(dist.read_text("direct_url.json") or "{}")
        info["modo"] = "editável" if direto.get("dir_info", {}).get("editable") else "instalado"
    except Exception:
        pass
    return info


def verificar(extras=None, importar=True, gpu=True, env_file=None, pasta_yaml=None):
    """Executa todas as verificações e devolve um dicionário (base do texto e do --json)."""
    resultado = {"python": sys.version.split()[0], "executavel": sys.executable, "avisos": []}
    try:
        resultado["lb_ds"] = _instalacao_lbds()
    except Exception as e:
        resultado["avisos"].append(f"falha ao identificar a instalação: {e}")

    try:
        requisitos, requires_python, fonte, avisos = carregar_requisitos()
        resultado["avisos"] += avisos
        resultado["fonte_requisitos"] = fonte
        resultado["requires_python"] = requires_python
        if requires_python and satisfaz(resultado["python"], requires_python) is False:
            resultado["python_ok"] = False
        else:
            resultado["python_ok"] = True
        grupos = agrupar(requisitos) if requisitos else {"base": {}}
        resultado["extras_disponiveis"] = sorted(g for g in grupos if g != "base")
        pedidos = set(extras or [])
        # "todos" e "completo" cobrem os extras de uso; o [dev] (pytest) só é exigido por nome
        extras_uso = set(resultado["extras_disponiveis"]) - {"completo", "dev"}
        if "todos" in pedidos:
            pedidos = (pedidos - {"todos"}) | extras_uso
        if "completo" in pedidos:
            pedidos = (pedidos - {"completo"}) | extras_uso
        desconhecidos = pedidos - set(grupos)
        if desconhecidos:
            resultado["avisos"].append(f"extras desconhecidos ignorados: {', '.join(sorted(desconhecidos))}")
        resultado["extras_exigidos"] = sorted(pedidos & set(grupos))
        resultado["pacotes"] = verificar_pacotes(grupos, {"base"} | set(resultado["extras_exigidos"]), importar)
    except Exception as e:
        resultado["avisos"].append(f"falha na verificação de pacotes: {e}")
        resultado.setdefault("pacotes", [])
        resultado.setdefault("python_ok", True)

    if gpu:
        try:
            resultado["gpu"] = verificar_gpu()
        except Exception as e:
            resultado["gpu"] = {"erro": str(e)}
    try:
        resultado["variaveis"] = verificar_variaveis(env_file=env_file, pasta_yaml=pasta_yaml)
    except Exception as e:
        resultado["variaveis"] = {"erro": str(e)}

    problemas_base = (not resultado.get("python_ok", True)) or any(
        p["status"] == "erro" and p["grupo"] == "base" for p in resultado["pacotes"])
    problemas_extra = any(p["status"] == "erro" and p["grupo"] != "base" for p in resultado["pacotes"])
    resultado["codigo_saida"] = 1 if problemas_base else (2 if problemas_extra else 0)
    return resultado


def _comandos_correcao(r):
    cmds, notas = [], []
    base = [p for p in r["pacotes"] if p["grupo"] == "base" and p["status"] == "erro"]
    if base:
        cmds.append("pip install " + " ".join(f'"{p["pacote"]}{p["requisito"] if p["requisito"] != "(qualquer)" else ""}"'
                                               for p in base))
        notas.append("ou reinstale o pacote: pip install --upgrade lb-ds  (em um clone: pip install -e .)")
    extras = sorted({p["grupo"] for p in r["pacotes"] if p["grupo"] != "base" and p["status"] == "erro"})
    if extras:
        cmds.append(f'pip install "lb-ds[{",".join(extras)}]"')
    if cmds and r.get("gpu", {}).get("torch") not in (None, "não instalado"):
        notas.append("ambiente com torch já configurado: gere as versões testadas com "
                     "lbds-ambiente --constraints restricoes.txt e acrescente -c restricoes.txt ao pip, "
                     "para não alterar torch/vLLM")
    for p in r["pacotes"]:
        if p.get("dica"):
            notas.append(f'{p["pacote"]}: {p["dica"]}')
    if not r.get("python_ok", True):
        notas.insert(0, f'Python {r["python"]} não atende {r.get("requires_python")}: use outro interpretador.')
    return cmds, list(dict.fromkeys(notas))


_RE_TAGS_COR = re.compile(r"</?(?:azul|vermelho|amarelo|laranja|verde|cinza|branco|chumbo|navy)>", re.I)


def _obter_impressor():
    """Usa print_cores quando disponível; em ambiente quebrado, remove as tags de cor."""
    try:
        from lbds.core.print_utils import print_cores
        return lambda msg: print_cores(msg, color_auto=False)
    except Exception:
        return lambda msg: print(_RE_TAGS_COR.sub("", msg))


def imprimir(r):
    p = _obter_impressor()
    linha = "=" * 72
    p(f"<cinza>{linha}</cinza>")
    p(f"🩺 <azul>lbds-ambiente</azul> — <navy>lb-ds {r.get('lb_ds', {}).get('versao', '?')}</navy>")
    p(f"<cinza>{linha}</cinza>")
    lb = r.get("lb_ds", {})
    req_py = "" if r.get("python_ok", True) else f"  <vermelho>✗ requer {r.get('requires_python')}</vermelho>"
    p(f"🐍 Python      : <navy>{r['python']}</navy> <cinza>({r['executavel']})</cinza>{req_py}")
    p(f"📦 lb-ds       : <navy>{lb.get('modo', '?')}</navy> <cinza>em {lb.get('local', '?')}</cinza>")
    p(f"📄 Requisitos  : <cinza>{r.get('fonte_requisitos') or '—'}</cinza>")

    p("\n<azul>## 📦 Pacotes</azul>")
    grupo_atual = None
    for item in r["pacotes"]:
        if item["grupo"] != grupo_atual:
            grupo_atual = item["grupo"]
            rotulo = "base" if grupo_atual == "base" else f"extra [{grupo_atual}]"
            estado = "" if grupo_atual == "base" or item["exigido"] else "  <cinza>(informativo — use --extras para exigir)</cinza>"
            p(f"\n  <navy>{rotulo}</navy>{estado}")
        st = item["status"]
        simb = SIMBOLO.get(st, "?")
        nome = f"{item['pacote']:<24}"
        vers = f"{str(item.get('instalada') or '-'):<14}"
        req = f"{item['requisito']:<12}"
        nota = f"  <cinza>({item['nota']})</cinza>" if item.get("nota") else ""
        extra = f" — {item['detalhe']}" if item.get("detalhe") else ""
        if st == "ok":
            p(f"   <verde>{simb}</verde> {nome} <verde>{vers}</verde> <cinza>requer {req}</cinza>{nota}")
        elif st == "erro":
            p(f"   <vermelho>{simb}</vermelho> <vermelho>{nome}</vermelho> <vermelho>{vers}</vermelho> <cinza>requer {req}</cinza>{nota}<vermelho>{extra}</vermelho>")
        elif st == "aviso":
            p(f"   <amarelo>{simb}</amarelo> <amarelo>{nome}</amarelo> <amarelo>{vers}</amarelo> <cinza>requer {req}</cinza>{nota}<amarelo>{extra}</amarelo>")
        else:
            p(f"   <cinza>{simb} {nome} {vers} requer {req}{extra}</cinza>")

    gpu = r.get("gpu")
    if gpu is not None:
        p("\n<azul>## 🖥️  GPU</azul>")
        smi = gpu.get("nvidia_smi")
        if isinstance(smi, list):
            for g in smi:
                p(f"   <verde>✓</verde> nvidia-smi: <navy>{g}</navy>")
        elif smi is not None:
            if str(smi).startswith("erro:"):
                p(f"   <amarelo>⚠</amarelo> nvidia-smi: <amarelo>{smi}</amarelo>")
            else:
                p(f"   <cinza>— nvidia-smi: {smi}</cinza>")
        t = gpu.get("torch")
        if isinstance(t, dict):
            gpus_txt = f" | <verde>{', '.join(t.get('gpus', []))}</verde>" if t.get("gpus") else ""
            if t.get("disponivel"):
                p(f"   <verde>✓</verde> torch <navy>{t.get('versao')}</navy> | CUDA <navy>{t.get('cuda') or '-'}</navy> | GPU disponível: <verde>sim</verde>{gpus_txt}")
                for i, (nome, mem, cc) in enumerate(zip(t.get("gpus", []), t.get("memoria_gb", []), t.get("compute", []))):
                    p(f"   <verde>✓</verde> GPU[{i}] <navy>{nome}</navy> | {mem} GB | compute {cc}")
                sdpa = t.get("sdpa") or {}
                if sdpa:
                    estados = " | ".join(f"{k} {'<verde>ativo</verde>' if v else '<amarelo>inativo</amarelo>'}"
                                         for k, v in sdpa.items())
                    simb = "<verde>✓</verde>" if sdpa.get("flash") else "<amarelo>⚠</amarelo>"
                    p(f"   {simb} SDPA (PyTorch): {estados}")
                    if sdpa.get("flash"):
                        p("     <cinza>sem o pacote flash-attn, o treino usa SDPA no Full FT (full_com_sdpa: true) e eager no LoRA</cinza>")
            else:
                p(f"   <cinza>—</cinza> torch <navy>{t.get('versao')}</navy> | CUDA <cinza>{t.get('cuda') or '-'}</cinza> | GPU disponível: <amarelo>não</amarelo>")
        elif t is not None:
            if str(t).startswith(("import ", "erro")):
                p(f"   <amarelo>⚠</amarelo> torch: <amarelo>{t}</amarelo>")
            else:
                p(f"   <cinza>— torch: {t}</cinza>")
        if gpu.get("erro"):
            p(f"   <amarelo>⚠ {gpu['erro']}</amarelo>")

    v = r.get("variaveis", {})
    p("\n<azul>## 🔑 Variáveis de ambiente</azul> <cinza>(só presença; valores não são exibidos)</cinza>")
    if v.get("erro"):
        p(f"   <amarelo>⚠ falha na verificação: {v['erro']}</amarelo>")
    else:
        arq_env = f"<navy>{v['arquivo_env']}</navy>" if v.get("arquivo_env") else "<cinza>não encontrado</cinza>"
        p(f"   📄 arquivo .env: {arq_env}")
        for aviso in v.get("avisos", []):
            p(f"   <amarelo>⚠ {aviso}</amarelo>")
        for g in v.get("grupos", []):
            p(f"\n  <navy>{g['grupo']}</navy>")
            for item in g["variaveis"]:
                if item["definida"]:
                    pasta = ""
                    if "pasta_existe" in item:
                        pasta = " — <verde>pasta existe</verde>" if item["pasta_existe"] else " — <amarelo>⚠ pasta não existe</amarelo>"
                    p(f"   <verde>✓</verde> {item['variavel']:<28} <verde>definida ({item['origem']})</verde>{pasta}")
                else:
                    p(f"   <cinza>— {item['variavel']:<28} não definida  ({item['descricao']})</cinza>")

    if r.get("avisos"):
        p("\n<amarelo>## ⚠️  Avisos</amarelo>")
        for a in r["avisos"]:
            p(f"   <amarelo>⚠ {a}</amarelo>")

    cmds, notas = _comandos_correcao(r)
    p("\n<azul>## 📋 Resultado</azul>")
    if r["codigo_saida"] == 0:
        extras_txt = f" (com os extras: {', '.join(r.get('extras_exigidos', []))})" if r.get("extras_exigidos") else ""
        p(f"   ✅ <verde>Ambiente pronto para o lb-ds{extras_txt}.</verde>")
    else:
        onde = "na instalação base." if r["codigo_saida"] == 1 else "nos extras exigidos."
        p(f"   ❌ <vermelho>Há problemas {onde}</vermelho>")
    if cmds:
        p("\n   🛠️  <amarelo>Para corrigir:</amarelo>")
        for c in cmds:
            p(f"     <navy>{c}</navy>")
    for n in notas:
        p(f"   💡 <cinza>{n}</cinza>")


def texto_constraints() -> str:
    """Versões testadas (``VERSOES_TESTADAS``) no formato de restrições do pip."""
    linhas = [
        f"# Versões com que o lb-ds {__version__} foi testado (gerado por lbds-ambiente --constraints).",
        "# Uso: pip install \"lb-ds[completo]\" -c restricoes.txt --extra-index-url "
        "https://download.pytorch.org/whl/cu128",
        "# O índice do PyTorch traz o torch com CUDA; troque cu128 pela versão de CUDA da sua GPU.",
        "# Restrições só fixam a versão de quem for instalado; não instalam pacotes.",
    ]
    linhas += [f"{nome}=={versao}" for nome, versao in sorted(CFG.VERSOES_TESTADAS.items())]
    return "\n".join(linhas) + "\n"


def escrever_constraints(destino: str) -> int:
    texto = texto_constraints()
    if destino == "-":
        sys.stdout.write(texto)
        return 0
    if os.path.exists(destino):
        print(f"❌ {destino} já existe; escolha outro nome ou apague o arquivo.", file=sys.stderr)
        return 1
    Path(destino).write_text(texto, encoding="utf-8")
    print(f"✅ {len(CFG.VERSOES_TESTADAS)} versões testadas gravadas em {destino}")
    print(f'   pip install "lb-ds[completo]" -c {destino} --extra-index-url https://download.pytorch.org/whl/cu128')
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="lbds-ambiente",
        description="Verifica pacotes, GPU e variáveis de ambiente usados pelo lb-ds e orienta a correção.")
    parser.add_argument("--extras", nargs="+", default=[], metavar="EXTRA",
                        help="extras a exigir (ex.: bert vllm apis-extras; 'todos' = todos os de uso, sem o dev)")
    parser.add_argument("--sem-importar", action="store_true",
                        help="não testa o import dos pacotes (mais rápido; só versões)")
    parser.add_argument("--sem-gpu", action="store_true", help="não verifica GPU/torch")
    parser.add_argument("--env", dest="env_file", default=None, metavar="ARQUIVO",
                        help="arquivo .env a considerar (padrão: mesma busca das CLIs)")
    parser.add_argument("--yaml", dest="caminho_yaml", default=None, metavar="ARQUIVO",
                        help="YAML de referência para a busca do .env (como nas CLIs)")
    parser.add_argument("--json", action="store_true", help="saída em JSON")
    parser.add_argument("--constraints", nargs="?", const="-", default=None, metavar="ARQUIVO",
                        help="grava as versões com que o lb-ds foi testado no formato do 'pip -c' "
                             "(sem ARQUIVO: imprime) e encerra")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    if args.constraints is not None:
        return escrever_constraints(args.constraints)

    pasta_yaml = os.path.dirname(os.path.abspath(args.caminho_yaml)) if args.caminho_yaml else None
    r = verificar(extras=args.extras, importar=not args.sem_importar, gpu=not args.sem_gpu,
                  env_file=args.env_file, pasta_yaml=pasta_yaml)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        imprimir(r)
    return r["codigo_saida"]


if __name__ == "__main__":
    sys.exit(main())
