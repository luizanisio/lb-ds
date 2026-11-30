#!/usr/bin/env python3

"""
Autor: Luiz Anísio
Fonte: https://github.com/luizanisio/lb-ds

CLI de treinamento (``lbds-treinar`` / ``python -m lbds treinar``).

Uso:
    lbds-treinar [CONFIG.yaml] [--treinar] [--reset]
    lbds-treinar CONFIG.yaml --datasets          # dry-run dos datasets
    lbds-treinar CONFIG.yaml --graficos          # regenera os gráficos do treino
    lbds-treinar --consolidar-graficos [PASTA]   # junta os PNGs dos treinos em graficos/

* Se CONFIG.yaml for omitido, exibe menu interativo para seleção do arquivo.
* Se nenhuma ação for informada, exibe menu interativo de ações de treinamento.
* Para avaliação, predição e exportação, use: lbds-predizer

Este módulo não importa PyTorch: as ações leves (``--help``, ``--datasets``, ``--dicas``,
``--graficos``, ``--validar``, ``--criar-exemplo``, ``--consolidar-graficos``) funcionam
sem o stack de treino. Só ``--treinar`` exige ``pip install "lb-ds[treino]"``.
"""

import argparse
import os
import sys

import yaml

from lbds import versao_completa
from lbds._cli import adicionar_args_comuns, carregar_env_cli, resolver_config
from lbds.core.print_utils import print_cores, exibir_menu_opcoes
from lbds.treinamento.config import YamlTreinamento
from lbds.treinamento.logging import get_logger, configurar_logging

logger = get_logger(__name__)


def _create_default_cfg(path: str) -> None:
    template = {
        "curriculum": {
            "predicao": {
                "pasta": "../saidas/predicoes",
            },
            "saida": {
                "pasta": "../saidas/gold",
                "formato": "texto",
            },
            "entrada": {
                "pasta": "../saidas/textos",
                "prompt_template": "../prompts/template.txt",
                "tag_texto": "<<TEXTO>>",
            },
            "divisao": [
                {
                    "arquivo": "../divisao.csv",
                    "alias": "Principal",
                    "tipo": "lora",
                    "pace_epochs": 1,
                    "proporcao": [
                        {"treino": 0.70},
                        {"validacao": 0.15},
                        {"teste": 0.15}
                    ]
                }
            ],
            "validacao": {
                "exigir_json_valido": True,
                "exigir_ids_pareados": True,
            },
        },
        "misc": {
            "log_level": "INFO",
            "env_chave_criptografia": "",
        },
        "modelo": {
            "base_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
            "saida": "../modelos/qwen2.5-1.5b-refleg20k-v01",
        },
        "treinamento": {
            "flash_attention_2": True,
            "liger_kernel": True,
            "eval_steps": "15%",
            "batch_size": 2,
            "grad_batch_size": 5,
            "num_train_epochs": 1,
            "max_seq_length": 4096,
            "learning_rate": 2e-4,
            "save_checkpoints": True,
            "save_checkpoints_qtd": 1,
            "resume_from_checkpoint": True,
            "warmup_steps": 5,
            "nbits": 4,
            "train_on_responses_only": True,
        },
        "lora": {
            "r": 8,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
        }
    }
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(template, fp, sort_keys=False, allow_unicode=True)


def _selecionar_yaml_treino():
    """Exibe menu de seleção de YAML na pasta atual com opções de treinamento."""
    from lbds.core.menu import escolher_yaml

    return escolher_yaml(
        pasta='./',
        chave_obrigatoria='modelo',
        titulo='Selecione o arquivo de configuração para treinamento',
        padrao_recente=True,
        opcoes_extras=[
            ("Gerar YAML padrão", "_CRIAR_NOVO"),
            ("Sair", None),
        ]
    )


def _modo_interativo_treinar(yaml_path: str):
    """
    Exibe menu interativo com ações de treinamento.

    Returns:
        Nome da ação escolhida ou None se cancelou
    """
    from lbds.treinamento.actions import (
        _exibir_cabecalho_modelo, _verificar_checkpoints_existem, _detectar_tipo_modelo_saida,
    )

    yaml_config = YamlTreinamento(yaml_path, validar_caminhos=False)
    _exibir_cabecalho_modelo(yaml_config)

    # Status atual
    tipo_modelo = _detectar_tipo_modelo_saida(yaml_config.modelo.saida)
    tem_checkpoints, qtd_checkpoints = _verificar_checkpoints_existem(yaml_config)

    print_cores("\n📊 STATUS ATUAL:", color_auto=False)
    if tipo_modelo == 'lora':
        print_cores("   ✅ Modelo LoRA treinado encontrado", color_auto=False)
    elif tipo_modelo == 'full':
        print_cores("   ✅ Modelo FULL fine-tuned encontrado", color_auto=False)
    else:
        print_cores("   ❌ Nenhum modelo treinado encontrado", color_auto=False)

    if tem_checkpoints:
        print_cores(f"   💾 {qtd_checkpoints} checkpoint(s) disponível(is)", color_auto=False)
    else:
        print_cores("   💾 Nenhum checkpoint encontrado", color_auto=False)

    # Menu
    itens = [
        ('1', 'treinar',        'Iniciar ou continuar treinamento'),
        ('2', 'reset+treinar',  'Limpar tudo e treinar do zero'),
        ('3', 'reset',          'Limpar treinamento atual'),
        ('---',),
        ('0', 'sair',           'Cancelar e sair'),
    ]

    try:
        escolha = exibir_menu_opcoes(
            titulo='<azul>📋 AÇÕES DE TREINAMENTO:</azul>',
            itens=itens,
        )

        mapa_acoes = {
            '1': 'treinar', 'treinar': 'treinar', 'train': 'treinar',
            '2': 'reset+treinar',
            '3': 'reset', 'reset': 'reset',
            '0': None, 'sair': None, 'exit': None, 'quit': None,
        }

        acao = mapa_acoes.get(escolha)

        if escolha not in mapa_acoes:
            logger.warning(f"Opção inválida: '{escolha}'")
            return None

        return acao

    except (KeyboardInterrupt, EOFError):
        logger.info("\nOperação cancelada pelo usuário.")
        return None


def _criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lbds-treinar",
        description="Fine-tune LLMs (Gemma, Qwen, Llama, DeepSeek) com configuração YAML.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Sem argumentos: modo interativo (seleciona YAML e ação via menu).

Para avaliação, predição e exportação, use: lbds-predizer

Exemplos:
  %(prog)s                                 # Modo interativo completo
  %(prog)s config.yaml                     # Seleciona ação via menu
  %(prog)s config.yaml --treinar           # Inicia treinamento
  %(prog)s config.yaml --reset --treinar   # Limpa e treina do zero
  %(prog)s config.yaml --datasets          # Relatório dos datasets (dry-run)
  %(prog)s config.yaml --graficos          # Regenera gráficos do treinamento
  %(prog)s config.yaml --validar           # Valida o YAML
  %(prog)s --criar-exemplo novo.yaml       # Cria YAML de exemplo (curriculum)
  %(prog)s --consolidar-graficos           # Junta os PNGs dos treinos em graficos/
"""
    )
    adicionar_args_comuns(parser)
    parser.add_argument("--config", default=None, metavar="CONFIG",
                        help="Arquivo YAML com as configurações (opcional: se omitido, exibe menu)")

    # Ações de treinamento
    parser.add_argument("--treinar", action="store_true",
                        help="Inicia ou continua o treinamento")
    parser.add_argument("--datasets", action="store_true",
                        help="Gera e exibe relatório de instâncias e filtros dos datasets (dry-run)")
    parser.add_argument("--reset", action="store_true",
                        help="Limpa treinamento atual (checkpoints e modelo LoRA)")

    # Injeção de dicas
    parser.add_argument("--dicas", action="store_true",
                        help="Injeta comentários de dicas no YAML de configuração")

    # Gráficos
    parser.add_argument("--graficos", action="store_true",
                        help="Regenera os gráficos estatísticos do treinamento (loss, tokens, hardware)")
    parser.add_argument("--consolidar-graficos", nargs="?", const="", default=None, metavar="PASTA",
                        help="Copia os PNGs de cada NomeModelo(<protocolo>)/treinamento/ para graficos/ "
                             "(PASTA: pasta do experimento ou treinos/; padrão: diretório atual)")

    # Validação e exemplo de YAML
    parser.add_argument("--validar", action="store_true",
                        help="Valida o YAML e exibe o resumo da configuração")
    parser.add_argument("--corrigir", action="store_true",
                        help="Valida o YAML e pergunta sobre ajustes (interativo)")
    parser.add_argument("--criar-exemplo", type=str, default=None, metavar="ARQUIVO",
                        help="Cria YAML de exemplo (curriculum) e sai")

    # Opções
    parser.add_argument("--log-level", type=str, default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Nível de log (sobrescreve misc.log_level do YAML)")
    return parser


def _validar_yaml(cfg_path: str, corrigir: bool) -> int:
    """``--validar`` / ``--corrigir``: valida o YAML (e, no modo corrigir, pergunta ajustes)."""
    from lbds.treinamento.config import ValidadorInterativo, _perguntar_criar_exemplo

    if not os.path.isfile(cfg_path):
        if not _perguntar_criar_exemplo(cfg_path):
            return 1
        if not corrigir:
            return 0

    if corrigir:
        try:
            ValidadorInterativo(cfg_path).executar()
        except Exception as e:
            print(f"❌ Erro: {e}")
            import traceback
            traceback.print_exc()
            return 1
        return 0

    try:
        config = YamlTreinamento(cfg_path, validar_caminhos=True)
        print(config.info())
        print("\n✅ Configuração válida!")
        return 0
    except Exception as e:
        print(f"❌ Erro: {e}")
        print("\n💡 Dica: Use --corrigir para corrigir problemas de configuração")
        print(f"   lbds-treinar {cfg_path} --corrigir")
        return 1


def _exigir_stack() -> bool:
    """Confere o stack de treino antes de importar o motor; mostra as instruções se faltar algo."""
    from lbds.treinamento import exigir_stack_treino
    try:
        exigir_stack_treino()
        return True
    except ImportError as e:
        print(f"❌ {e}", file=sys.stderr)
        return False


def _info_cuda() -> None:
    import torch
    if torch.cuda.is_available():
        logger.info(f"CUDA disponível — {torch.cuda.device_count()} GPU(s) detectada(s)")
    else:
        logger.warning("CUDA não disponível — treinamento será na CPU (muito mais lento)")


def main(argv=None) -> int:
    """Ponto de entrada de ``lbds-treinar`` / ``python -m lbds treinar``."""
    from lbds._entradas import CODIGO_DEPENDENCIA

    parser = _criar_parser()
    args = parser.parse_args(argv)
    cfg_path = resolver_config(parser, args)

    # --- Ações que não usam o YAML de treino ---
    if args.criar_exemplo:
        from lbds.treinamento.config import criar_yaml_exemplo_curriculum
        criar_yaml_exemplo_curriculum(args.criar_exemplo)
        print(f"✅ Exemplo criado: {args.criar_exemplo}")
        return 0

    if args.consolidar_graficos is not None:
        from lbds.treinamento.consolidar_graficos import main as consolidar
        return consolidar(args.consolidar_graficos or None)

    carregar_env_cli(args.env_file, cfg_path)

    # --- Resolve YAML (menu se não fornecido) ---
    if cfg_path is None:
        resultado = _selecionar_yaml_treino()
        if resultado == "_CRIAR_NOVO":
            nome = "novo_treinamento.yaml"
            _create_default_cfg(nome)
            logger.info(
                f"✅ Arquivo de configuração criado: '{nome}'.\n"
                "   Revise os parâmetros e execute novamente."
            )
            return 0
        if resultado is None:
            return 0
        cfg_path = resultado

    if args.validar or args.corrigir:
        return _validar_yaml(cfg_path, corrigir=args.corrigir)

    if not os.path.exists(cfg_path):
        _create_default_cfg(cfg_path)
        logger.info(
            f"Arquivo de configuração criado em '{cfg_path}'.\n"
            "Revise os parâmetros e execute novamente para iniciar o treinamento."
        )
        return 0

    # --- Configura logging ---
    log_level_padrao = "INFO"
    try:
        yaml_config = YamlTreinamento(cfg_path, validar_caminhos=False)
        log_level_padrao = yaml_config.misc.log_level
    except Exception:
        pass

    nivel_log = args.log_level if args.log_level else log_level_padrao
    configurar_logging(nivel=nivel_log)

    logger.debug(f"Log level configurado: {nivel_log} (CLI: {args.log_level}, YAML: {log_level_padrao})")
    logger.info(f"<cinza>lbds-treinar — lb-ds {versao_completa()} | Python {sys.version.split()[0]}</cinza>")

    # --- Injeção de dicas (antes de CUDA) ---
    if args.dicas:
        from lbds.treinamento.actions import executar_injetar_dicas
        executar_injetar_dicas(cfg_path)

    if args.graficos and not args.treinar and not args.reset:
        # Modo apenas gráficos: regenera a partir dos dados em disco
        yaml_config = YamlTreinamento(cfg_path)
        from lbds.treinamento.avaliar import gerar_graficos_estatisticos
        report_path = gerar_graficos_estatisticos(yaml_config)
        if report_path:
            logger.info(f"\n✅ Relatório estatístico gerado: {report_path}")
        else:
            logger.warning("⚠️ Sem dados de métricas suficientes para gerar gráficos.")
        return 0

    if args.datasets and not args.treinar and not args.reset:
        # Modo apenas dry-run: gera relatório e sai
        from lbds.treinamento.datasets_relatorio import gerar_relatorio_datasets
        gerar_relatorio_datasets(cfg_path, print_console=True)
        return 0

    if args.dicas and not args.treinar and not args.reset:
        return 0

    from lbds.treinamento.actions import executar_treinar, executar_reset

    if not (args.treinar or args.reset):
        # Modo interativo: menu de ações de treinamento
        acao = _modo_interativo_treinar(cfg_path)
        if acao in ('treinar', 'reset+treinar'):
            if not _exigir_stack():
                return CODIGO_DEPENDENCIA
            _info_cuda()
            executar_treinar(cfg_path, reset=(acao == 'reset+treinar'))
        elif acao == 'reset':
            executar_reset(cfg_path, confirmar=True)
    elif args.treinar:
        # Ação explícita via CLI
        if not _exigir_stack():
            return CODIGO_DEPENDENCIA
        _info_cuda()
        executar_treinar(cfg_path, reset=args.reset)
    else:
        executar_reset(cfg_path, confirmar=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
