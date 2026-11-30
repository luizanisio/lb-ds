#!/usr/bin/env python3
"""
Autor: Luiz Anísio
Fonte: https://github.com/luizanisio/lb-ds

Consolida os gráficos de treinamento de um experimento (``lbds-treinar --consolidar-graficos``).

Pode ser executado:
  - Da pasta do experimento (ex: pubmed-experimento/)  → busca em ./treinos/
  - Da pasta treinos/ diretamente                      → busca em ./
  - De qualquer pasta, informando uma das duas: lbds-treinar --consolidar-graficos PASTA

Funcionalidades:
  1. Confere a convenção NomeModelo(<protocolo>) das subpastas de treino
  2. Detecta YAMLs de treinamento (contêm chaves 'modelo' e 'treinamento')
  3. Oferece regenerar os gráficos antes de consolidar (via lbds-treinar --graficos)
  4. Copia PNGs das subpastas <pasta>/treinamento/ para graficos/(<protocolo>)<arquivo>.png

Exemplo de renomeação:
  Qwen2.5-1.5B-Instruct(b)/treinamento/uso_hardware_grafico.png
  → graficos/(b)uso_hardware_grafico.png

Convenção: toda subpasta com ``treinamento/`` deve terminar em ``(<protocolo>)``, e cada
protocolo deve aparecer uma só vez (senão um gráfico sobrescreveria o outro em graficos/).
Se não for assim, a consolidação para com um erro que lista as pastas, sem copiar nada.
Subpastas sem ``treinamento/`` (como a própria graficos/) são ignoradas, assim como as
exportações do ``lbds-predizer --merge`` (``NomeModelo(<protocolo>)(merged_16bit)`` e
``(export_<formato>)``), que copiam o ``treinamento/`` do treino de origem.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


class ErroConvencaoProtocolo(ValueError):
    """Subpastas de treino fora da convenção ``NomeModelo(<protocolo>)``."""


#: sufixo das pastas geradas por ``lbds-predizer --merge`` (cópias de um treino, não treinos)
_RE_EXPORTACAO = re.compile(r"\((merged|export)_[^)]+\)$")


def extrair_protocolo(nome_pasta: str) -> str | None:
    """Extrai o texto entre parênteses no nome da pasta. Ex: 'Qwen2.5-1.5B-Instruct(d1)' → 'd1'."""
    match = re.search(r"\(([^)]+)\)$", nome_pasta)
    return match.group(1) if match else None


def detectar_pasta_treinos(cwd: Path) -> Path | None:
    """Detecta a pasta que contém as subpastas de treinamento.

    Retorna o caminho se encontrar subpastas com protocolo (parênteses),
    verificando primeiro o CWD e depois ./treinos/.
    """
    for candidata in [cwd, cwd / "treinos"]:
        if not candidata.is_dir():
            continue
        for item in candidata.iterdir():
            if item.is_dir() and extrair_protocolo(item.name):
                return candidata
    return None


def detectar_pasta_experimento(cwd: Path, pasta_treinos: Path) -> Path:
    """Retorna a pasta do experimento (onde ficam os YAMLs).

    Se estamos na pasta treinos/, o experimento é o pai.
    Se estamos na pasta do experimento, é o próprio CWD.
    """
    if cwd == pasta_treinos:
        return pasta_treinos.parent
    return cwd


def _eh_yaml_treinamento(caminho: Path) -> bool:
    """Verifica se um YAML é de treinamento checando as chaves 'modelo' e 'treinamento'."""
    try:
        with open(caminho, encoding="utf-8") as f:
            dados = yaml.safe_load(f)
        if not isinstance(dados, dict):
            return False
        return "modelo" in dados and "treinamento" in dados
    except Exception:
        return False


def listar_yamls_treinamento(pasta_experimento: Path) -> list[Path]:
    """Retorna lista de YAMLs de treinamento encontrados na pasta do experimento."""
    yamls = []
    for arq in sorted(pasta_experimento.glob("*.yaml")):
        if _eh_yaml_treinamento(arq):
            yamls.append(arq)
    return yamls


def regenerar_graficos(yamls: list[Path], pasta_experimento: Path) -> None:
    """Executa ``lbds treinar <yaml> --graficos`` para cada YAML, num subprocesso por YAML."""
    for i, yaml_path in enumerate(yamls, 1):
        nome = yaml_path.name
        print(f"\n  [{i}/{len(yamls)}] {nome}")
        try:
            resultado = subprocess.run(
                [sys.executable, "-m", "lbds", "treinar", str(yaml_path), "--graficos"],
                cwd=str(pasta_experimento),
                timeout=300,
            )
            if resultado.returncode != 0:
                print(f"    ⚠️  Saiu com código {resultado.returncode}")
        except subprocess.TimeoutExpired:
            print(f"    ⚠️  Timeout ao processar {nome}")
        except Exception as e:
            print(f"    ❌ Erro: {e}")


def _pastas_de_treino(base: Path) -> list[Path]:
    """Subpastas de ``base`` que têm ``treinamento/``, em ordem alfabética (sem as exportações do merge)."""
    return [p for p in sorted(base.iterdir())
            if (p / "treinamento").is_dir() and not _RE_EXPORTACAO.search(p.name)]


def validar_convencao(base: Path) -> None:
    """Confere a convenção ``NomeModelo(<protocolo>)`` das subpastas de treino de ``base``.

    Raises:
        ErroConvencaoProtocolo: com a lista das subpastas sem ``(<protocolo>)`` no fim do
            nome e dos protocolos repetidos.
    """
    sem_protocolo = []
    por_protocolo: dict[str, list[str]] = {}
    for pasta_treino in _pastas_de_treino(base):
        protocolo = extrair_protocolo(pasta_treino.name)
        if protocolo is None:
            sem_protocolo.append(pasta_treino.name)
        else:
            por_protocolo.setdefault(protocolo, []).append(pasta_treino.name)
    repetidos = {p: nomes for p, nomes in por_protocolo.items() if len(nomes) > 1}
    if not sem_protocolo and not repetidos:
        return
    linhas = [f"Subpastas de treino fora da convenção NomeModelo(<protocolo>) em {base}:"]
    if sem_protocolo:
        linhas.append("  Sem (<protocolo>) no fim do nome:")
        linhas += [f"    - {nome}" for nome in sem_protocolo]
    if repetidos:
        linhas.append("  Protocolo repetido (um gráfico sobrescreveria o outro em graficos/):")
        for protocolo, nomes in repetidos.items():
            linhas.append(f"    - ({protocolo}): {', '.join(nomes)}")
    linhas.append("Renomeie as pastas ou mova as que não fazem parte do experimento. Nada foi copiado.")
    raise ErroConvencaoProtocolo("\n".join(linhas))


def listar_pngs(base: Path) -> list[tuple[Path, str]]:
    """Retorna lista de (caminho_png, novo_nome) para todos os PNGs encontrados.

    Confere antes a convenção (``validar_convencao``), então lança ErroConvencaoProtocolo
    em vez de pular pastas fora dela.
    """
    validar_convencao(base)
    arquivos = []
    for pasta_treino in _pastas_de_treino(base):
        protocolo = extrair_protocolo(pasta_treino.name)
        for png in sorted((pasta_treino / "treinamento").glob("*.png")):
            novo_nome = f"({protocolo}){png.name}"
            arquivos.append((png, novo_nome))
    return arquivos


def main(pasta: str | None = None) -> int:
    """Consolida os gráficos a partir de ``pasta`` (padrão: diretório atual).

    Returns:
        Código de saída: 0 (consolidado ou nada a copiar), 1 (pasta não encontrada ou
        convenção de nomes violada).
    """
    cwd = Path(pasta).resolve() if pasta else Path.cwd()
    base = detectar_pasta_treinos(cwd)

    if base is None:
        print("Erro: nenhuma pasta de treinamento encontrada.")
        print(f"  Diretório: {cwd}")
        print("  Execute da pasta do experimento ou da pasta treinos/, ou informe uma delas:")
        print("  lbds-treinar --consolidar-graficos PASTA")
        return 1

    try:
        validar_convencao(base)
    except ErroConvencaoProtocolo as e:
        print(f"❌ {e}")
        return 1

    pasta_experimento = detectar_pasta_experimento(cwd, base)

    # --- Fase 1: Detectar YAMLs e oferecer regeneração ---
    yamls = listar_yamls_treinamento(pasta_experimento)

    if yamls:
        print(f"\n📋 {len(yamls)} YAML(s) de treinamento encontrado(s) em {pasta_experimento.name}/:")
        for y in yamls:
            print(f"   • {y.name}")

        resposta = input("\nRegerar gráficos antes de consolidar? (s/N): ").strip().lower()
        if resposta in ("s", "sim", "y", "yes"):
            print(f"\n📈 Regenerando gráficos...")
            regenerar_graficos(yamls, pasta_experimento)
            print(f"\n✅ Regeneração concluída.")
    else:
        print(f"\nℹ️  Nenhum YAML de treinamento encontrado em {pasta_experimento.name}/.")

    # --- Fase 2: Consolidar PNGs ---
    destino = base / "graficos"
    try:
        arquivos = listar_pngs(base)
    except ErroConvencaoProtocolo as e:
        print(f"❌ {e}")
        return 1

    print(f"\n📂 Consolidação de gráficos:")
    print(f"   Origem:   {base}")
    print(f"   Destino:  {destino}")
    print(f"   Arquivos: {len(arquivos)} PNGs encontrados")

    if not arquivos:
        print("   Nenhum arquivo para copiar.")
        return 0

    input("\nPressione Enter para consolidar...")

    # Limpar e recriar a pasta destino
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir()

    for png, novo_nome in arquivos:
        shutil.copy2(png, destino / novo_nome)

    print(f"\n✅ {len(arquivos)} arquivos copiados com sucesso.")
    return 0
