# -*- coding: utf-8 -*-
"""``lbds-exemplos``: baixa a pasta ``exemplos/`` do repositório para a pasta local.

Evita o ``git clone`` para quem só quer rodar os exemplos. Baixa o zip do GitHub
da tag da versão instalada (``v<versão>``), para que os YAMLs casem com o código;
se a tag não existir, usa o ramo ``main`` e avisa. Só usa a biblioteca padrão.
"""
import argparse
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from lbds import __version__

REPOSITORIO = "https://github.com/luizanisio/lb-ds"
PASTA_ZIP = "exemplos"


def _url_zip(ref: str) -> str:
    tipo = "heads" if ref == "main" else "tags"
    return f"{REPOSITORIO}/archive/refs/{tipo}/{ref}.zip"


def _baixar(ref: str) -> bytes:
    url = _url_zip(ref)
    print(f"⬇️  Baixando {url}")
    with urllib.request.urlopen(url, timeout=120) as resposta:
        return resposta.read()


def _baixar_com_fallback(ref):
    """Baixa a ref pedida; sem ref, tenta a tag da versão e depois ``main``."""
    if ref:
        return _baixar(ref), ref
    tag = f"v{__version__}"
    try:
        return _baixar(tag), tag
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        print(f"⚠️  Tag {tag} não encontrada; usando o ramo main "
              f"(os exemplos podem ser mais novos que o lb-ds {__version__} instalado).")
        return _baixar("main"), "main"


def _membros_exemplos(zf: zipfile.ZipFile):
    """Pares (membro, caminho relativo a exemplos/) dos arquivos da pasta de exemplos.

    O zip do GitHub tem uma pasta raiz (``lb-ds-<ref>/``), que é descartada.
    """
    for info in zf.infolist():
        if info.is_dir():
            continue
        partes = PurePosixPath(info.filename).parts
        if len(partes) < 3 or partes[1] != PASTA_ZIP:
            continue
        relativo = PurePosixPath(*partes[2:])
        if relativo.is_absolute() or ".." in relativo.parts:
            continue  # proteção contra caminhos maliciosos no zip
        yield info, relativo


def extrair(conteudo: bytes, destino: Path, nomes=None) -> int:
    """Extrai os exemplos do zip para ``destino``. Retorna o nº de arquivos gravados.

    ``nomes`` restringe a extração a subpastas de ``exemplos/`` (ex.: ``["summa"]``).
    """
    with zipfile.ZipFile(io.BytesIO(conteudo)) as zf:
        membros = list(_membros_exemplos(zf))
        if not membros:
            raise ValueError("o arquivo baixado não contém a pasta 'exemplos/'")
        if nomes:
            disponiveis = sorted({m[1].parts[0] for m in membros if len(m[1].parts) > 1})
            faltando = [n for n in nomes if n not in disponiveis]
            if faltando:
                raise ValueError(f"exemplo(s) inexistente(s): {', '.join(faltando)}. "
                                 f"Disponíveis: {', '.join(disponiveis)}")
            membros = [m for m in membros if m[1].parts[0] in nomes]
        for info, relativo in membros:
            alvo = destino.joinpath(*relativo.parts)
            alvo.parent.mkdir(parents=True, exist_ok=True)
            alvo.write_bytes(zf.read(info))
    return len(membros)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="lbds-exemplos",
        description="Baixa os exemplos do lb-ds (YAMLs, dados e notebooks) para uma pasta local, "
                    "sem precisar de git clone.",
    )
    parser.add_argument("destino", nargs="?", default="exemplos",
                        help="pasta de destino (padrão: ./exemplos)")
    parser.add_argument("--exemplo", action="append", metavar="NOME",
                        help="baixa só este exemplo (ex.: puil, summa, json_sintetico, scripts); "
                             "pode ser repetido")
    parser.add_argument("--ref", default=None,
                        help=f"tag ou ramo do GitHub (padrão: v{__version__}, com fallback para main)")
    parser.add_argument("--forcar", action="store_true",
                        help="grava mesmo se a pasta de destino já tiver arquivos (sobrescreve os de mesmo nome)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    destino = Path(args.destino)
    if destino.exists() and any(destino.iterdir()) and not args.forcar:
        print(f"❌ A pasta '{destino}' já existe e não está vazia. "
              f"Use outro destino ou --forcar para sobrescrever.", file=sys.stderr)
        return 1

    try:
        conteudo, ref = _baixar_com_fallback(args.ref)
        total = extrair(conteudo, destino, args.exemplo)
    except urllib.error.HTTPError as e:
        print(f"❌ Falha no download ({e.code}): {e.url}", file=sys.stderr)
        return 2
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"❌ Sem acesso ao GitHub: {e}. Verifique a conexão ou use git clone {REPOSITORIO}",
              file=sys.stderr)
        return 2
    except (ValueError, zipfile.BadZipFile) as e:
        print(f"❌ {e}", file=sys.stderr)
        return 2

    print(f"✅ {total} arquivos de exemplo ({ref}) gravados em: {destino.resolve()}")
    primeiro = args.exemplo[0] if args.exemplo else "puil"
    print(f"   Cada exemplo tem um README.md com os comandos. Comece por: {destino / primeiro / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
