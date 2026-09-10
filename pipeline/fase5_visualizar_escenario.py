#!/usr/bin/env python3
"""
fase5_visualizar_escenario.py — Visualizador interactivo de un escenario individual.
Genera scatter (real vs pred) + perfil 1D (líneas real/pred) con 5 métricas en título.

Uso (desde src/):
  ../.eitenv/bin/python -u pipeline/fase5_visualizar_escenario.py
"""
import os
import re
import ast
import json
import numpy as np
import torch

# Backend matplotlib ANTES de importar pyplot
# Intentar TkAgg si hay display Y tkinter disponible, sino Agg
try:
    import tkinter
    HAVE_TK = True
except ImportError:
    HAVE_TK = False

import matplotlib
if os.environ.get('DISPLAY') and HAVE_TK:
    matplotlib.use('TkAgg')
else:
    matplotlib.use('Agg')

import matplotlib.pyplot as plt

from eit_utils import (
    cargar_y_preparar, construir_arq_m1, predecir,
    N_VOLTAJES_208, SIGMA_MIN, SIGMA_MAX,
)
import scipy.io as sio
import matplotlib.tri as tri

# ============================================================
# PARÁMETROS DE USUARIO (modificar aquí)
# ============================================================
CASO = 'C'                    # 'A' | 'B' | 'C' | 'D'
SPLIT = 'auto'                # 'train' | 'val' | 'test' | 'auto'
IDX_ESCENARIO = 1616        # índice global del dataset (mejor NRMSE p10 caso_C)
GUARDAR_PNG = True            # guardar figura en resultados_fase5/
# ============================================================

# Rutas absolutas basadas en ubicación del script (funciona desde cualquier directorio)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # src/
DIR_F2 = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase2')
DIR_SALIDA = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase5')
DIR_MALLA = os.path.join(BASE_DIR, 'pipeline', 'malla')
CASO_FEAT337 = ('caso_B', 'caso_D')
COL_INI_MOM = N_VOLTAJES_208 + 1
N_SIGMA = 844
UMBRAL_OBJETO = 40.0


def cargar_malla():
    """Carga nodos y elementos de la malla FEM."""
    nodos = sio.loadmat(os.path.join(DIR_MALLA, 'nodos_mesh.mat'))['nodes']
    elems = sio.loadmat(os.path.join(DIR_MALLA, 'elems_mesh.mat'))['elems'] - 1  # 0-indexed
    return nodos, elems


def crear_triangulacion(nodos, elems):
    """Crea triangulación matplotlib para tripcolor."""
    return tri.Triangulation(nodos[:, 0], nodos[:, 1], elems)


def plotear_sigma_en_malla(ax, triang, sigma, titulo, vmin=0, vmax=100):
    """Dibuja sigma en la malla FEM usando tripcolor."""
    tcf = ax.tripcolor(triang, sigma, shading='flat', cmap='viridis', vmin=vmin, vmax=vmax)
    ax.triplot(triang, 'k-', lw=0.15, alpha=0.3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(titulo, fontsize=10)
    plt.colorbar(tcf, ax=ax, fraction=0.046, pad=0.04, label='σ (S/m)')
    return tcf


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
    if not os.path.exists(path):
        raise FileNotFoundError(f'No se encontró indices_splits.txt en {path}')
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
    if not os.path.exists(exp_path):
        raise FileNotFoundError(f'No se encontró experimento en {exp_path}')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'No se encontró modelo en {model_path}')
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


def resolver_indice_y_split(caso_key, split, idx_escenario):
    """
    Valida que idx_escenario esté en el split indicado.
    Si SPLIT='auto', busca en train+val+test.
    Retorna (split_encontrado, idx_local_en_split).
    """
    splits = parse_indices_splits()
    key = f'{caso_key}_M1_seed30'
    if key not in splits:
        raise ValueError(f'No se encontró split para {key}')

    if split == 'auto':
        for s in ('train', 'val', 'test'):
            idxs = splits[key][s]
            pos = np.where(idxs == idx_escenario)[0]
            if len(pos) > 0:
                return s, pos[0]
        raise ValueError(f'Índice {idx_escenario} no encontrado en ningún split de {caso_key}')
    else:
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'SPLIT inválido: {split}. Use train|val|test|auto')
        idxs = splits[key][split]
        pos = np.where(idxs == idx_escenario)[0]
        if len(pos) == 0:
            raise ValueError(f'Índice {idx_escenario} NO está en split {split} de {caso_key}. '
                             f'Use SPLIT="auto" para buscar en todos.')
        return split, pos[0]


def main():
    import json
    os.makedirs(DIR_SALIDA, exist_ok=True)

    caso_key = f'caso_{CASO}'
    print(f"=" * 60)
    print(f"FASE 5 - VISUALIZADOR ESCENARIO INDIVIDUAL")
    print(f"=" * 60)
    print(f"Caso: {caso_key}")
    print(f"Split solicitado: {SPLIT}")
    print(f"Índice escenario: {IDX_ESCENARIO}")

    # 1. Resolver split e índice local
    split_encontrado, idx_local = resolver_indice_y_split(caso_key, SPLIT, IDX_ESCENARIO)
    print(f"→ Encontrado en split: {split_encontrado} (posición local: {idx_local})")

    # 2. Cargar modelo
    print(f"\nCargando modelo...")
    modelo = cargar_modelo(caso_key)

    # 3. Preparar features del split completo (necesario para scaler)
    splits = parse_indices_splits()
    idx_split = splits[f'{caso_key}_M1_seed30'][split_encontrado]
    X_split, gt_split = preparar_features_test(caso_key, idx_split)

    # 4. Inferir solo el escenario solicitado
    X_uno = X_split[idx_local:idx_local+1]
    gt_uno = gt_split[idx_local:idx_local+1]
    pred_uno = predecir(modelo, X_uno)

    gt = gt_uno[0]
    pred = pred_uno[0]

    # 5. Calcular 5 métricas
    met = metricas_escenario(gt, pred)
    print(f"\nMétricas (844 elementos):")
    for k, v in met.items():
        print(f"  {k}: {v:.4f}")

    # 6. Cargar malla para visualización en malla
    print(f"\nCargando malla FEM...")
    nodos, elems = cargar_malla()
    triang = crear_triangulacion(nodos, elems)

    # 6. Graficar: 2x2 grid
    # Fila 1: Scatter + Perfil 1D
    # Fila 2: Sigma Real en malla + Sigma Predicho en malla
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Fila 1, Col 1: Scatter real vs pred ---
    ax1 = axes[0, 0]
    ax1.scatter(gt, pred, s=8, alpha=0.6, color='#4C72B0', edgecolors='none')
    lim = [0, 110]
    ax1.plot(lim, lim, 'k--', lw=1, alpha=0.5)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_xlabel('σ real (S/m)')
    ax1.set_ylabel('σ pred (S/m)')
    ax1.set_title('Scatter: Real vs Predicho', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')

    # --- Fila 1, Col 2: Perfil 1D (líneas) ---
    ax2 = axes[0, 1]
    x_idx = np.arange(N_SIGMA)
    ax2.plot(x_idx, gt, 'b-', lw=1.2, label='Real', alpha=0.8)
    ax2.plot(x_idx, pred, 'r-', lw=1.2, label='Predicho', alpha=0.8)
    ax2.axhline(y=UMBRAL_OBJETO, color='gray', linestyle=':', lw=0.8, label=f'Umbral objeto ({UMBRAL_OBJETO})')
    ax2.set_xlabel('Índice elemento σ (1-844)')
    ax2.set_ylabel('Conductividad (S/m)')
    ax2.set_title('Perfil 1D: Real vs Predicho', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 110)

    # --- Fila 2, Col 1: Sigma REAL en malla ---
    plotear_sigma_en_malla(axes[1, 0], triang, gt, 'σ REAL en malla FEM', vmin=0, vmax=100)

    # --- Fila 2, Col 2: Sigma PREDICHO en malla ---
    plotear_sigma_en_malla(axes[1, 1], triang, pred, 'σ PREDICHO en malla FEM', vmin=0, vmax=100)

    # Título general con 5 métricas
    met_str = (f"MAE={met['MAE']:.3f}  MAPE={met['MAPE']:.2f}%  "
               f"SMAPE={met['SMAPE']:.2f}%  RMSE={met['RMSE']:.3f}  NRMSE={met['NRMSE']:.4f}")
    fig.suptitle(f'{caso_key} | Split: {split_encontrado} | Índice global: {IDX_ESCENARIO} | '
                 f'Índice local: {idx_local}\n{met_str}', fontsize=10)

    plt.tight_layout()

    # 7. Guardar PNG si solicitado
    if GUARDAR_PNG:
        fname = f'viz_{caso_key}_idx{IDX_ESCENARIO}_{split_encontrado}.png'
        ruta = os.path.join(DIR_SALIDA, fname)
        plt.savefig(ruta, dpi=150, bbox_inches='tight')
        print(f"\nFigura guardada: {ruta}")

    # 8. Mostrar
    plt.show()


if __name__ == '__main__':
    import json
    main()