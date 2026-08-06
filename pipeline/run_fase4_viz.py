#!/usr/bin/env python3
"""
run_fase4_viz.py — Visualización de resultados EIT (Fase 4). Genera 6 figuras
en pipeline/resultados_fase4/ a partir de los modelos M1 de resultados_fase2/.
Uso (desde src/):
  ../.eitenv/bin/python pipeline/run_fase4_viz.py
"""
import os, json
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from sklearn.metrics import confusion_matrix, cohen_kappa_score

from eit_utils import (
    cargar_y_preparar, split_estratificado, predecir, calcular_metricas,
    FORMAS, FILAS_POR_FORMA, UMBRAL_OBJETO, SIGMA_MIN, SIGMA_MAX, N_VOLTAJES_208,
)
from run_fase3_eval import preparar_features_test, cargar_modelo, SEMILLAS

DIR_F2     = 'pipeline/resultados_fase2'
DIR_MALLA  = 'pipeline/malla'
DIR_SALIDA = 'pipeline/resultados_fase4'

C_AZA = '#4C72B0'; C_NAR = '#DD8452'; C_VER = '#55A868'; C_ROJ = '#C44E52'
COLORES = {'caso_A': C_AZA, 'caso_B': C_NAR, 'caso_C': C_VER, 'caso_D': C_ROJ}
ETIQ = {'caso_A': 'A (Adj+Mon, orig)', 'caso_B': 'B (Custom, orig)',
        'caso_C': 'C (Adj+Mon, sint)', 'caso_D': 'D (Custom, sint)'}
CASOS = ['caso_A', 'caso_B', 'caso_C', 'caso_D']
COL_INI_MOM = N_VOLTAJES_208 + 1   # 209


def mape_elemental(gt, pred):
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(gt >= UMBRAL_OBJETO,
                       np.abs(pred - gt) / (gt + 1e-12) * 100, np.nan)
    suma = np.nansum(rel, axis=0)
    cuen = np.sum(~np.isnan(rel), axis=0)
    out = np.full(rel.shape[1], np.nan)
    m = cuen > 0
    out[m] = suma[m] / cuen[m]
    return out


def rmse_elemental(gt, pred):
    return np.sqrt(np.mean((pred - gt) ** 2, axis=0))


def cargar_predicciones(semilla):
    """Carga el modelo de la semilla dada y predice sobre su test. Devuelve dict."""
    out = {}
    for caso in CASOS:
        print(f"  {caso} (seed={semilla})...")
        X_te, idx_te, gt = preparar_features_test(caso, semilla)
        modelo = cargar_modelo(caso, semilla)
        pred = predecir(modelo, X_te)
        out[caso] = {
            'gt': gt, 'pred': pred, 'errors_abs': np.abs(pred - gt),
            'mape_elemental': mape_elemental(gt, pred),
            'rmse_elemental': rmse_elemental(gt, pred),
            'bin_gt': (gt >= UMBRAL_OBJETO).ravel(),
            'bin_pred': (pred >= UMBRAL_OBJETO).ravel(),
            'cm': confusion_matrix((gt >= UMBRAL_OBJETO).ravel(),
                                   (pred >= UMBRAL_OBJETO).ravel()),
            'idx_test': idx_te,
        }
    return out