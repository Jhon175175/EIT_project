#!/usr/bin/env python3
"""
run_fase3_eval.py — Evaluación general y desglose por forma (Fase 3).
SIN reentrenar: carga los 12 modelos M1 de resultados_fase2/ y los evalúa
sobre el test correspondiente de cada caso/semilla.

Uso (desde src/):
  ../.eitenv/bin/python pipeline/run_fase3_eval.py
Salidas en pipeline/resultados_fase3/
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from eit_utils import (
    cargar_y_preparar, construir_arq_m1,
    split_fijo_paper, split_estratificado,
    predecir, calcular_metricas,
    FORMAS, FILAS_POR_FORMA, N_VOLTAJES_208,
)

DIR_F2 = 'pipeline/resultados_fase2'
DIR_SALIDA = 'pipeline/resultados_fase3'
SEMILLAS = [30, 150, 600]
CASOS = ['caso_A', 'caso_B', 'caso_C', 'caso_D']
CASO_FEAT337 = ('caso_B', 'caso_D')
COL_INI_MOM = N_VOLTAJES_208 + 1  # 209


def obtener_splits(caso, semilla, n):
    if caso in ('caso_A', 'caso_B'):
        return split_fijo_paper(n)
    return split_estratificado(n, semilla)


def preparar_features_test(caso, semilla):
    """Retorna (X_test_preprocesado, idx_test, gt_test) reproduciendo Fase 2."""
    X, sig = cargar_y_preparar(caso)
    idx_tr, _, idx_te = obtener_splits(caso, semilla, len(X))
    X_te = X[idx_te]
    if caso in CASO_FEAT337:
        scaler = StandardScaler()
        scaler.fit(X[idx_tr][:, COL_INI_MOM:])
        X_te = X_te.copy()
        X_te[:, COL_INI_MOM:] = scaler.transform(X_te[:, COL_INI_MOM:])
    return X_te, idx_te, sig[idx_te]


def cargar_modelo(caso, semilla):
    exp = json.load(open(f'{DIR_F2}/experimento_{caso}_M1_seed{semilla}.json'))
    modelo = construir_arq_m1(exp['input_dim'])
    modelo.load_state_dict(torch.load(f'{DIR_F2}/modelo_{caso}_M1_seed{semilla}.pth',
                                      map_location='cpu'))
    return modelo


def evaluar_caso(caso, semilla):
    X_te, idx_te, gt = preparar_features_test(caso, semilla)
    modelo = cargar_modelo(caso, semilla)
    pred = predecir(modelo, X_te)
    return calcular_metricas(gt, pred), idx_te, gt, pred
