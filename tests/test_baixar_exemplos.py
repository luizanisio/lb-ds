# -*- coding: utf-8 -*-
"""Testes do lbds-exemplos sem rede: o zip do GitHub é simulado em memória."""
import io
import zipfile

import pytest

from lbds import exemplos


def _zip_github(arquivos):
    """Zip no formato do GitHub: tudo dentro de uma pasta raiz ``lb-ds-<ref>/``."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("lb-ds-0.1.0/", "")
        for nome, conteudo in arquivos.items():
            zf.writestr(f"lb-ds-0.1.0/{nome}", conteudo)
    return buf.getvalue()


ZIP = _zip_github({
    "README.md": "raiz",
    "src/lbds/__init__.py": "",
    "exemplos/puil/02_comparar.yaml": "a: 1",
    "exemplos/puil/dados/x.csv": "id\n1",
    "exemplos/summa/README.md": "summa",
    "exemplos/../fora.txt": "nao",
})


def test_extrai_somente_a_pasta_exemplos(tmp_path):
    total = exemplos.extrair(ZIP, tmp_path)
    assert total == 3
    assert (tmp_path / "puil" / "02_comparar.yaml").read_text() == "a: 1"
    assert (tmp_path / "puil" / "dados" / "x.csv").exists()
    assert (tmp_path / "summa" / "README.md").exists()
    assert not (tmp_path / "README.md").exists()
    assert not (tmp_path / "src").exists()
    assert not (tmp_path.parent / "fora.txt").exists()


def test_filtra_por_exemplo(tmp_path):
    assert exemplos.extrair(ZIP, tmp_path, ["summa"]) == 1
    assert not (tmp_path / "puil").exists()


def test_exemplo_inexistente_lista_os_disponiveis(tmp_path):
    with pytest.raises(ValueError, match="puil, summa"):
        exemplos.extrair(ZIP, tmp_path, ["nada"])


def test_zip_sem_exemplos(tmp_path):
    with pytest.raises(ValueError, match="exemplos/"):
        exemplos.extrair(_zip_github({"README.md": "x"}), tmp_path)


def test_nao_sobrescreve_pasta_com_arquivos(tmp_path, monkeypatch):
    (tmp_path / "existente.txt").write_text("x")
    monkeypatch.setattr(exemplos, "_baixar", lambda ref: pytest.fail("não deveria baixar"))
    assert exemplos.main([str(tmp_path)]) == 1


def test_fallback_para_main_sem_a_tag(tmp_path, monkeypatch):
    import urllib.error

    pedidos = []

    def falso(ref):
        pedidos.append(ref)
        if ref != "main":
            raise urllib.error.HTTPError(exemplos._url_zip(ref), 404, "Not Found", None, None)
        return ZIP

    monkeypatch.setattr(exemplos, "_baixar", falso)
    assert exemplos.main([str(tmp_path / "ex")]) == 0
    assert pedidos == [f"v{exemplos.__version__}", "main"]
    assert (tmp_path / "ex" / "puil" / "02_comparar.yaml").exists()
