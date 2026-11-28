# -*- coding: utf-8 -*-
"""Comparação multi-métrica de extrações JSON e estatística (CLI ``lbds-comparar``).

Módulos principais: ``pipeline`` (CLI), ``json_analise`` (JsonAnalise), ``estatistica``
(Friedman, Nemenyi, Wilcoxon + Holm), ``bayesiana`` (baycomp/ROPE), ``bertscore`` e
``sbert`` (requerem o extra ``[bert]`` apenas quando as métricas são calculadas).
"""
