#!/usr/bin/env python3
"""
fase5_percentil_escenarios.py — Consulta percentil de escenarios por métrica.
Filtra índices en el percentil solicitado, ordena, imprime tabla TOP_N y opcionalmente guarda .txt.

Uso (desde src/):
  ../.eitenv/bin/python -u pipeline/fase5_percentil_escenarios.py
"""
import os
import re
import ast
import json
import numpy as np
import torch
import pandas as pd

from eit_utils import (
    cargar_y_preparar, construir_arq_m1, predecir,
    N_VOLTAJES_208, SIGMA_MIN, SIGMA_MAX,
)

# ============================================================
# PARÁMETROS DE USUARIO (modificar aquí)
# ============================================================
CASO = 'C'                    # 'A' | 'B' | 'C' | 'D'
METRICA = 'NRMSE'             # 'MAE' | 'MAPE' | 'SMAPE' | 'RMSE' | 'NRMSE'
PERCENTIL = 10                # 10=p10 (mejores), 90=p90 (peores), etc.
SPLIT = 'test'                # 'train' | 'val' | 'test' | 'all'
TOP_N = 20                    # filas a mostrar en tabla
ORDENAR = 'desc'              # 'desc'=mayor error primero, 'asc'=menor error primero
GUARDAR_TABLA = True          # guardar lista índices en .txt
# ============================================================

# Rutas absolutas basadas en ubicación del script (funciona desde cualquier directorio)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # src/
DIR_F2 = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase2')
DIR_SALIDA = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase5')
CASO_FEAT337 = ('caso_B', 'caso_D')
COL_INI_MOM = N_VOLTAJES_208 + 1
N_SIGMA = 844


def metricas_escenario(gt, pred):
    """5 métricas sobre 844 elementos (sin filtro σ≥40)."""
    mae = np.mean(np.abs(pred - gt))
    mape = np.mean(np.abs(pred - gt) / (gt + 1e-12)) * 100
    smape = np.mean(2 * np.abs(pred - gt) / (np.abs(pred) + np.abs(gt) + 1e-12)) * 100
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    nrmse = rmse / 99.0
    return dict(MAE=mae, MAPE=mape, SMAPE=smape, RMSE=rmse, NRMSE=nrmse)


def parse_indices_splits():
    """Parsea indices_splits.txt → dict {key: {train, val, test: np.array}}."""
    path = os.path.join(DIR_F2, 'indices_splits.txt')
    splits = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, rest = line.split(':', 1)
            key = key.strip()
            match_train = re.search(r'train=(\[.*?\])', rest)
            match_val = re.search(r'val=(\[.*?\])', rest)
            match_test = re.search(r'test=(\[.*?\])', rest)
            if match_train:
                splits[key] = {
                    'train': np.array(ast.literal_eval(match_train.group(1)), dtype=int),
                    'val': np.array(ast.literal_eval(match_val.group(1)), dtype=int),
                    'test': np.array(ast.literal_eval(match_test.group(1)), dtype=int),
                }
    return splits


def cargar_modelo(caso_key):
    """Carga modelo entrenado para el caso (seed=30)."""
    exp_path = os.path.join(DIR_F2, f'experimento_{caso_key}_M1_seed30.json')
    model_path = os.path.join(DIR_F2, f'modelo_{caso_key}_M1_seed30.pth')
    with open(exp_path, 'r') as f:
        exp = json.load(f)
    modelo = construir_arq_m1(exp['input_dim'])
    modelo.load_state_dict(torch.load(model_path, map_location='cpu'))
    return modelo


def preparar_features_test(caso, idx_array):
    """Retorna (X_preprocesado, gt) reproduciendo Fase 2/3."""
    from sklearn.preprocessing import StandardScaler
    X, sig = cargar_y_preparar(caso)
    X_te = X[idx_array]
    gt_te = sig[idx_array]
    if caso in CASO_FEAT337:
        idx_train = np.setdiff1d(np.arange(len(X)), idx_array)
        scaler = StandardScaler()
        scaler.fit(X[idx_train][:, COL_INI_MOM:])
        X_te = X_te.copy()
        X_te[:, COL_INI_MOM:] = scaler.transform(X_te[:, COL_INI_MOM:])
    return X_te, gt_te


def obtener_indices_split(caso_key, split):
    """Retorna array de índices globales para el split solicitado."""
    splits = parse_indices_splits()
    key = f'{caso_key}_M1_seed30'
    if key not in splits:
        raise ValueError(f'No se encontró split para {key}')

    if split == 'all':
        idx_all = np.concatenate([splits[key]['train'], splits[key]['val'], splits[key]['test']])
        return np.sort(idx_all)
    elif split in ('train', 'val', 'test'):
        return splits[key][split]
    else:
        raise ValueError(f'SPLIT inválido: {split}. Use train|val|test|all')


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)

    caso_key = f'caso_{CASO}'
    metrica_key = METRICA.upper()

    # Validar métrica
    metricas_validas = ['MAE', 'MAPE', 'SMAPE', 'RMSE', 'NRMSE']
    if metrica_key not in metricas_validas:
        raise ValueError(f'METRICA inválida: {METRICA}. Use: {metricas_validas}')

    # Validar ORDENAR
    if ORDENAR not in ('asc', 'desc'):
        raise ValueError(f'ORDENAR inválido: {ORDENAR}. Use asc|desc')

    # Validar PERCENTIL
    if not (0 <= PERCENTIL <= 100):
        raise ValueError(f'PERCENTIL debe estar entre 0 y 100')

    print(f"=" * 70)
    print(f"FASE 5 - CONSULTA PERCENTIL ESCENARIOS")
    print(f"=" * 70)
    print(f"Caso: {caso_key}")
    print(f"Métrica: {metrica_key}")
    print(f"Percentil: {PERCENTIL} (p{PERCENTIL})")
    print(f"Split: {SPLIT}")
    print(f"Top N: {TOP_N}")
    print(f"Ordenar: {ORDENAR} ({'mayor error primero' if ORDENAR=='desc' else 'menor error primero'})")

    # 1. Obtener índices del split
    idx_split = obtener_indices_split(caso_key, SPLIT)
    print(f"\nEscenarios en split '{SPLIT}': {len(idx_split)}")

    # 2. Cargar modelo
    print(f"Cargando modelo...")
    modelo = cargar_modelo(caso_key)

    # 3. Preparar features del split completo (para scaler correcto)
    X_split, gt_split = preparar_features_test(caso_key, idx_split)

    # 4. Inferir sobre TODO el split
    print(f"Inferiendo sobre {len(idx_split)} escenarios...")
    pred_split = predecir(modelo, X_split)

    # 5. Calcular métrica por escenario
    print(f"Calculando {metrica_key} por escenario...")
    metricas_lista = []
    for i in range(len(gt_split)):
        met = metricas_escenario(gt_split[i], pred_split[i])
        metricas_lista.append(met[metrica_key])

    metricas_arr = np.array(metricas_lista)
    print(f"  {metrica_key} - min: {metricas_arr.min():.4f}, max: {metricas_arr.max():.4f}, "
          f"mean: {metricas_arr.mean():.4f}, std: {metricas_arr.std():.4f}")

    # 6. Calcular percentil
    valor_percentil = np.percentile(metricas_arr, PERCENTIL)
    print(f"\nPercentil p{PERCENTIL} de {metrica_key}: {valor_percentil:.4f}")

    # 7. Filtrar índices en ese percentil
    if PERCENTIL <= 50:
        # p10, p25, p50 → mejores (valores MENORES o iguales al percentil)
        mask = metricas_arr <= valor_percentil
        descripcion = f'≤ p{PERCENTIL} (mejores)'
    else:
        # p75, p90, p95 → peores (valores MAYORES o iguales al percentil)
        mask = metricas_arr >= valor_percentil
        descripcion = f'≥ p{PERCENTIL} (peores)'

    idx_filtrados = idx_split[mask]
    met_filtradas = metricas_arr[mask]
    print(f"Escenarios en percentil {descripcion}: {len(idx_filtrados)}")

    # 8. Ordenar
    orden_idx = np.argsort(met_filtradas)
    if ORDENAR == 'desc':
        orden_idx = orden_idx[::-1]

    idx_ordenados = idx_filtrados[orden_idx]
    met_ordenadas = met_filtradas[orden_idx]

    # 9. Tomar TOP_N
    n_show = min(TOP_N, len(idx_ordenados))
    idx_top = idx_ordenados[:n_show]
    met_top = met_ordenadas[:n_show]

    # 10. Imprimir tabla
    print(f"\n{'='*70}")
    print(f"TOP {n_show} - {caso_key} | {metrica_key} | p{PERCENTIL} ({descripcion}) | {SPLIT} | {ORDENAR}")
    print(f"{'='*70}")
    print(f"{'Rank':>4}  {'Idx Global':>10}  {metrica_key:>10}")
    print(f"{'-'*4}  {'-'*10}  {'-'*10}")
    for rank, (idx_g, met_v) in enumerate(zip(idx_top, met_top), 1):
        print(f"{rank:>4}  {idx_g:>10}  {met_v:>10.4f}")
    print(f"{'='*70}")

    # 11. Guardar tabla si solicitado
    if GUARDAR_TABLA and len(idx_ordenados) > 0:
        fname = f'percentil_{caso_key}_{metrica_key}_p{PERCENTIL}_{SPLIT}_{ORDENAR}.txt'
        ruta = os.path.join(DIR_SALIDA, fname)
        # Guardar TODOS los índices filtrados (no solo TOP_N)
        np.savetxt(ruta, idx_ordenados, fmt='%d')
        print(f"\nLista completa ({len(idx_ordenados)} índices) guardada: {ruta}")

    print(f"\nCompletado.")


if __name__ == '__main__':
    main()