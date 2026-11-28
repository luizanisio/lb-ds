# -*- coding: utf-8 -*-
"""Gera o exemplo JSON SINTÉTICO: contratos fictícios e extrações simuladas.

⚠️  Todos os dados são fictícios (empresas, valores, datas e textos inventados).

Arquivos gerados (semente fixa, reprodutível):
  dados/documentos.csv      id, texto — o "documento" de onde extrair os campos
  dados/gabarito.parquet    chave, resposta (JSON correto), resumo, erro
  saidas/modelo_preciso.parquet  extração quase sempre correta
  saidas/modelo_medio.parquet    erros ocasionais (parte omitida, valor/data trocados, objeto resumido)
  saidas/modelo_fraco.parquet    erros frequentes, campos ausentes e partes inventadas

Uso (nesta pasta):
    python gerar_dados.py
    lbds-comparar 02_comparar.yaml
"""
import json
import random
from pathlib import Path

import pandas as pd

SEMENTE = 2026
N_DOCUMENTOS = 40
PASTA = Path(__file__).resolve().parent

TIPOS = ["Contrato de prestação de serviços", "Contrato de locação", "Contrato de fornecimento",
         "Termo aditivo", "Contrato de manutenção"]
EMPRESAS = ["Alfa Tecnologia Ltda.", "Beta Serviços S.A.", "Gama Engenharia Ltda.", "Delta Logística S.A.",
            "Épsilon Consultoria Ltda.", "Zeta Alimentos Ltda.", "Eta Energia S.A.", "Teta Construções Ltda.",
            "Iota Saúde Ltda.", "Capa Transportes S.A."]
CONTRATANTES = ["Município de Vila Serena", "Secretaria Estadual de Exemplo", "Universidade Fictícia do Norte",
                "Companhia Municipal de Águas de Ribeira", "Instituto Modelo de Pesquisa"]
OBJETOS = [
    "manutenção preventiva e corretiva de equipamentos de climatização",
    "fornecimento de refeições para o restaurante universitário",
    "locação de imóvel para instalação de unidade administrativa",
    "prestação de serviços de limpeza e conservação predial",
    "transporte de materiais entre as unidades da contratante",
    "consultoria para implantação de sistema de gestão documental",
    "fornecimento de energia solar para prédios públicos",
    "reforma da cobertura do ginásio poliesportivo",
]
PARTES_INVENTADAS = ["Ômega Holdings Ltda.", "Sigma Participações S.A."]


def _valor(rng: random.Random) -> str:
    v = rng.randrange(5_000, 900_000, 50)
    return f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def gerar_documento(i: int, rng: random.Random):
    tipo = rng.choice(TIPOS)
    contratante = rng.choice(CONTRATANTES)
    contratada = rng.choice(EMPRESAS)
    partes = [contratante, contratada]
    if rng.random() < 0.25:
        partes.append(rng.choice([e for e in EMPRESAS if e != contratada]) + " (interveniente)")
    data = f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    vigencia = str(rng.choice([6, 12, 24, 36]))
    objeto = rng.choice(OBJETOS)
    valor = _valor(rng)
    gabarito = {"tipo": tipo, "partes": partes, "valor": valor, "data_assinatura": data,
                "vigencia_meses": vigencia, "objeto": objeto}
    texto = (f"{tipo.upper()} Nº {100 + i}/2024. Pelo presente instrumento, de um lado {contratante}, "
             f"doravante CONTRATANTE, e de outro {contratada}, doravante CONTRATADA"
             + (f", com a interveniência de {partes[2].replace(' (interveniente)', '')}" if len(partes) > 2 else "")
             + f", celebram o presente contrato, que tem por objeto a {objeto}. O valor global é de {valor}, "
             f"com vigência de {vigencia} meses a contar da assinatura, ocorrida em {data[8:]}/{data[5:7]}/{data[:4]}.")
    return f"ct{i:03d}", texto, gabarito


def _perturbar(g: dict, rng: random.Random, p_erro: float, fraco: bool) -> dict:
    """Aplica erros típicos de extração com probabilidade p_erro por campo."""
    e = json.loads(json.dumps(g, ensure_ascii=False))
    if rng.random() < p_erro:  # parte omitida ou inventada
        if len(e["partes"]) > 1 and (not fraco or rng.random() < 0.5):
            e["partes"] = e["partes"][:-1]
        else:
            e["partes"].append(rng.choice(PARTES_INVENTADAS))
    if rng.random() < p_erro:  # valor com dígito trocado
        e["valor"] = e["valor"][:-5] + str(rng.randint(0, 9)) + e["valor"][-4:]
    if rng.random() < p_erro:  # data com dia trocado
        e["data_assinatura"] = e["data_assinatura"][:8] + f"{rng.randint(1, 28):02d}"
    if rng.random() < p_erro:  # objeto resumido
        palavras = e["objeto"].split()
        e["objeto"] = " ".join(palavras[: max(2, len(palavras) // 2)])
    if rng.random() < p_erro / 2:  # tipo genérico
        e["tipo"] = "Contrato"
    if fraco and rng.random() < p_erro:  # campo ausente
        e.pop(rng.choice(["vigencia_meses", "valor", "data_assinatura"]), None)
    return e


def _gravar(registros, arquivo: Path, modelo: str):
    linhas = [{"chave": chave,
               "resposta": json.dumps(resp, ensure_ascii=False),
               "resumo": json.dumps({"model": modelo, "prompt_tokens": 0, "completion_tokens": 0, "tempo": 0}),
               "erro": ""} for chave, resp in registros]
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_parquet(arquivo, index=False)


def main() -> None:
    rng = random.Random(SEMENTE)
    docs = [gerar_documento(i, rng) for i in range(1, N_DOCUMENTOS + 1)]
    (PASTA / "dados").mkdir(exist_ok=True)
    pd.DataFrame([{"id": c, "texto": t} for c, t, _ in docs]).to_csv(PASTA / "dados" / "documentos.csv", index=False)
    _gravar([(c, g) for c, _, g in docs], PASTA / "dados" / "gabarito.parquet", "gabarito")
    for nome, p_erro, fraco in [("modelo_preciso", 0.05, False), ("modelo_medio", 0.30, False), ("modelo_fraco", 0.60, True)]:
        r = random.Random(f"{SEMENTE}-{nome}")
        _gravar([(c, _perturbar(g, r, p_erro, fraco)) for c, _, g in docs], PASTA / "saidas" / f"{nome}.parquet", nome)
    print(f"✅ {N_DOCUMENTOS} documentos fictícios, gabarito e 3 extrações simuladas gravados em {PASTA}")


if __name__ == "__main__":
    main()
