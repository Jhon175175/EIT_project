#!/usr/bin/env python3
"""
run_fase3_eval_nueva.py — Evaluación Fase 3 con métricas nuevas (844 elementos, sin filtro σ≥40).
Carga 4 modelos entrenados en Fase 2 + splits de indices_splits.txt.
Genera 8 CSVs en pipeline/resultados_fase3/.
"""
import os
import json
import ast
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from eit_utils import (
    cargar_y_preparar, construir_arq_m1, predecir,
    FORMAS, FILAS_POR_FORMA, N_VOLTAJES_208,
    SIGMA_MIN, SIGMA_MAX,
)

DIR_F2 = 'pipeline/resultados_fase2'
DIR_SALIDA = 'pipeline/resultados_fase3'
CASOS = ['caso_A', 'caso_B', 'caso_C', 'caso_D']
CASO_FEAT337 = ('caso_B', 'caso_D')
COL_INI_MOM = N_VOLTAJES_208 + 1


def metricas_escenario(gt, pred):
    """Métricas por escenario (844 elementos, sin filtro σ≥40)."""
    mae = np.mean(np.abs(pred - gt))
    mape = np.mean(np.abs(pred - gt) / (gt + 1e-12)) * 100
    smape = np.mean(2 * np.abs(pred - gt) / (np.abs(pred) + np.abs(gt) + 1e-12)) * 100
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    nrmse = rmse / 99.0
    return dict(MAE=mae, MAPE=mape, SMAPE=smape, RMSE=rmse, NRMSE=nrmse)


def agregar(metricas_lista):
    """Agregación media ± std sobre lista de dicts de métricas."""
    df = pd.DataFrame(metricas_lista)
    return {k: (float(df[k].mean()), float(df[k].std())) for k in df.columns}


def parse_indices_splits():
    """Parsea indices_splits.txt y devuelve dict con indices de test por caso."""
    import re
    path = os.path.join(DIR_F2, 'indices_splits.txt')
    splits = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, rest = line.split(':', 1)
            key = key.strip()
            match = re.search(r'test=(\[.*?\])', rest)
            if match:
                test_str = match.group(1)
                test_idx = ast.literal_eval(test_str)
                splits[key] = np.array(test_idx, dtype=int)
    return splits


def preparar_features_test(caso, idx_test):
    """Retorna (X_test_preprocesado, gt_test) reproduciendo Fase 2."""
    X, sig = cargar_y_preparar(caso)
    X_te = X[idx_test]
    gt_te = sig[idx_test]
    if caso in CASO_FEAT337:
        idx_train = np.setdiff1d(np.arange(len(X)), idx_test)
        scaler = StandardScaler()
        scaler.fit(X[idx_train][:, COL_INI_MOM:])
        X_te = X_te.copy()
        X_te[:, COL_INI_MOM:] = scaler.transform(X_te[:, COL_INI_MOM:])
    return X_te, gt_te


def cargar_modelo(caso):
    """Carga modelo entrenado para el caso (seed=30)."""
    exp_path = os.path.join(DIR_F2, f'experimento_{caso}_M1_seed30.json')
    model_path = os.path.join(DIR_F2, f'modelo_{caso}_M1_seed30.pth')
    with open(exp_path, 'r') as f:
        exp = json.load(f)
    modelo = construir_arq_m1(exp['input_dim'])
    modelo.load_state_dict(torch.load(model_path, map_location='cpu'))
    return modelo


def evaluar_caso(caso, idx_test):
    """Evalúa un caso completo: retorna métricas por escenario, gt, pred."""
    X_te, gt = preparar_features_test(caso, idx_test)
    modelo = cargar_modelo(caso)
    pred = predecir(modelo, X_te)

    metricas_por_esc = []
    for i in range(len(gt)):
        met = metricas_escenario(gt[i], pred[i])
        metricas_por_esc.append(met)

    return metricas_por_esc, gt, pred


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)
    print("=" * 60)
    print("FASE 3 NUEVA - EVALUACIÓN CON MÉTRICAS 844 ELEMENTOS")
    print("=" * 60)

    splits = parse_indices_splits()

    metricas_por_caso = {}
    preds_por_caso = {}
    metricas_escenarios_por_caso = {}

    for caso in CASOS:
        key = f'{caso}_M1_seed30'
        idx_test = splits[key]
        print(f"\n--- Evaluando {caso} ({len(idx_test)} escenarios test) ---")

        metricas_esc, gt, pred = evaluar_caso(caso, idx_test)
        metricas_por_caso[caso] = metricas_esc
        preds_por_caso[caso] = (idx_test, gt, pred)
        metricas_escenarios_por_caso[caso] = metricas_esc

        # CSV por escenario
        df_esc = pd.DataFrame(metricas_esc)
        df_esc.index.name = 'idx_escenario'
        df_esc.to_csv(os.path.join(DIR_SALIDA, f'metricas_escenarios_{caso}.csv'))
        print(f"  Guardado: metricas_escenarios_{caso}.csv ({len(df_esc)} filas)")

    # 1. resumen_global.csv (4 filas A,B,C,D)
    filas_global = []
    for caso in CASOS:
        agg = agregar(metricas_por_caso[caso])
        fila = {'caso': caso}
        for met in ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']:
            mean_val, std_val = agg[met]
            fila[f'{met}_mean'] = round(mean_val, 4)
            fila[f'{met}_std'] = round(std_val, 4)
        filas_global.append(fila)
    df_global = pd.DataFrame(filas_global)
    df_global.to_csv(os.path.join(DIR_SALIDA, 'resumen_global.csv'), index=False)
    print(f"\nGuardado: resumen_global.csv ({len(df_global)} filas)")

    # 2. breakdown_formas.csv (12 filas: C/D × 6 formas)
    filas_forma = []
    for caso in ('caso_C', 'caso_D'):
        idx_test, gt, pred = preds_por_caso[caso]
        forma_idx = idx_test // FILAS_POR_FORMA
        for f, nombre in enumerate(FORMAS):
            mask = forma_idx == f
            if mask.sum() == 0:
                continue
            met_por_esc = []
            for i in np.where(mask)[0]:
                met = metricas_escenario(gt[i], pred[i])
                met_por_esc.append(met)
            agg = agregar(met_por_esc)
            fila = {'caso': caso, 'forma': nombre, 'n_escenarios': int(mask.sum())}
            for met in ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']:
                mean_val, std_val = agg[met]
                fila[f'{met}_mean'] = round(mean_val, 4)
                fila[f'{met}_std'] = round(std_val, 4)
            filas_forma.append(fila)
    df_forma = pd.DataFrame(filas_forma)
    df_forma.to_csv(os.path.join(DIR_SALIDA, 'breakdown_formas.csv'), index=False)
    print(f"Guardado: breakdown_formas.csv ({len(df_forma)} filas)")

    # 3. comparacion_patron_adj_mono.csv (A vs C: global + 6 formas)
    filas_comp_adj = []
    # Global
    for caso in ('caso_A', 'caso_C'):
        agg = agregar(metricas_por_caso[caso])
        fila = {'caso': caso, 'ambito': 'global', 'forma': ''}
        for met in ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']:
            mean_val, std_val = agg[met]
            fila[f'{met}_mean'] = round(mean_val, 4)
            fila[f'{met}_std'] = round(std_val, 4)
        filas_comp_adj.append(fila)
    # Por forma (solo C tiene formas; A no, así que global only para A)
    # Para C, desglose por forma
    idx_test_C, gt_C, pred_C = preds_por_caso['caso_C']
    forma_idx_C = idx_test_C // FILAS_POR_FORMA
    for f, nombre in enumerate(FORMAS):
        mask = forma_idx_C == f
        if mask.sum() == 0:
            continue
        met_por_esc = []
        for i in np.where(mask)[0]:
            met = metricas_escenario(gt_C[i], pred_C[i])
            met_por_esc.append(met)
        agg = agregar(met_por_esc)
        fila = {'caso': 'caso_C', 'ambito': 'forma', 'forma': nombre}
        for met in ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']:
            mean_val, std_val = agg[met]
            fila[f'{met}_mean'] = round(mean_val, 4)
            fila[f'{met}_std'] = round(std_val, 4)
        filas_comp_adj.append(fila)
    df_comp_adj = pd.DataFrame(filas_comp_adj)
    df_comp_adj.to_csv(os.path.join(DIR_SALIDA, 'comparacion_patron_adj_mono.csv'), index=False)
    print(f"Guardado: comparacion_patron_adj_mono.csv ({len(df_comp_adj)} filas)")

    # 4. comparacion_patron_custom.csv (B vs D: global + 6 formas)
    filas_comp_custom = []
    # Global
    for caso in ('caso_B', 'caso_D'):
        agg = agregar(metricas_por_caso[caso])
        fila = {'caso': caso, 'ambito': 'global', 'forma': ''}
        for met in ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']:
            mean_val, std_val = agg[met]
            fila[f'{met}_mean'] = round(mean_val, 4)
            fila[f'{met}_std'] = round(std_val, 4)
        filas_comp_custom.append(fila)
    # Por forma (solo D tiene formas)
    idx_test_D, gt_D, pred_D = preds_por_caso['caso_D']
    forma_idx_D = idx_test_D // FILAS_POR_FORMA
    for f, nombre in enumerate(FORMAS):
        mask = forma_idx_D == f
        if mask.sum() == 0:
            continue
        met_por_esc = []
        for i in np.where(mask)[0]:
            met = metricas_escenario(gt_D[i], pred_D[i])
            met_por_esc.append(met)
        agg = agregar(met_por_esc)
        fila = {'caso': 'caso_D', 'ambito': 'forma', 'forma': nombre}
        for met in ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']:
            mean_val, std_val = agg[met]
            fila[f'{met}_mean'] = round(mean_val, 4)
            fila[f'{met}_std'] = round(std_val, 4)
        filas_comp_custom.append(fila)
    df_comp_custom = pd.DataFrame(filas_comp_custom)
    df_comp_custom.to_csv(os.path.join(DIR_SALIDA, 'comparacion_patron_custom.csv'), index=False)
    print(f"Guardado: comparacion_patron_custom.csv ({len(df_comp_custom)} filas)")

    print(f"\n{'='*60}")
    print("FASE 3 NUEVA COMPLETA")
    print(f"Resultados en: {DIR_SALIDA}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()