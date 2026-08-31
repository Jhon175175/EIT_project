#!/usr/bin/env python3
"""
run_fase4_viz_nueva.py — Visualización Fase 4 nueva (4 figuras).
Genera 4 PNGs en pipeline/resultados_fase4/ a partir de métricas de Fase 3.
Uso (desde src/):
  ../.eitenv/bin/python -u pipeline/run_fase4_viz_nueva.py
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from eit_utils import (
    cargar_y_preparar, construir_arq_m1, predecir,
    FORMAS, FILAS_POR_FORMA, N_VOLTAJES_208,
    SIGMA_MIN, SIGMA_MAX, UMBRAL_OBJETO,
)

# Rutas absolutas basadas en ubicación del script (funciona desde cualquier directorio)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # src/
DIR_F2 = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase2')
DIR_F3 = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase3')
DIR_SALIDA = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase4')

C_AZA = '#4C72B0'
C_NAR = '#DD8452'
C_VER = '#55A868'
C_ROJ = '#C44E52'
COLORES = {'caso_A': C_AZA, 'caso_B': C_NAR, 'caso_C': C_VER, 'caso_D': C_ROJ}
ETIQ = {
    'caso_A': 'A (Adj+Mon, orig)',
    'caso_B': 'B (Custom, orig)',
    'caso_C': 'C (Adj+Mon, sint)',
    'caso_D': 'D (Custom, sint)'
}
CASOS = ['caso_A', 'caso_B', 'caso_C', 'caso_D']


def parse_indices_splits():
    import re, ast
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


def cargar_modelo(caso):
    exp_path = os.path.join(DIR_F2, f'experimento_{caso}_M1_seed30.json')
    model_path = os.path.join(DIR_F2, f'modelo_{caso}_M1_seed30.pth')
    with open(exp_path, 'r') as f:
        exp = json.load(f)
    modelo = construir_arq_m1(exp['input_dim'])
    import torch
    modelo.load_state_dict(torch.load(model_path, map_location='cpu'))
    return modelo


def preparar_features_test(caso, idx_test):
    from sklearn.preprocessing import StandardScaler
    CASO_FEAT337 = ('caso_B', 'caso_D')
    COL_INI_MOM = N_VOLTAJES_208 + 1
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


def cargar_datos_para_scatter():
    splits = parse_indices_splits()
    datos = {}
    for caso in CASOS:
        key = f'{caso}_M1_seed30'
        idx_test = splits[key]
        X_te, gt = preparar_features_test(caso, idx_test)
        modelo = cargar_modelo(caso)
        pred = predecir(modelo, X_te)
        datos[caso] = {'gt': gt, 'pred': pred, 'idx_test': idx_test}
    return datos


def figura_01_scatter(datos, resumen_global):
    """Fig 1: 2×2 scatter σ_real vs σ_pred con título SMAPE/NRMSE global.
    A/B usan hexbin (log scale) por errores grandes; C/D scatter normal."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, caso in zip(axes.ravel(), CASOS):
        r = datos[caso]
        gt_all = r['gt'].ravel()
        pred_all = r['pred'].ravel()
        lim = [0, 110]
        ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel('σ real (S/m)')
        ax.set_ylabel('σ pred (S/m)')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        row = resumen_global[resumen_global['caso'] == caso].iloc[0]
        smape = row['SMAPE_mean']
        nrmse = row['NRMSE_mean']

        if caso in ('caso_A', 'caso_B'):
            # A/B: errores grandes → hexbin con escala log para ver densidad
            hb = ax.hexbin(gt_all, pred_all, gridsize=50, cmap='Blues',
                           bins='log', mincnt=1, alpha=0.8)
            plt.colorbar(hb, ax=ax, label='log10(conteo)', fraction=0.05)
            ax.set_title(f"{ETIQ[caso]} (hexbin log)\nSMAPE={smape:.2f}, NRMSE={nrmse:.3f}", fontsize=10)
        else:
            # C/D: scatter normal
            ax.scatter(gt_all, pred_all, s=0.5, alpha=0.3, color=COLORES[caso])
            ax.set_title(f"{ETIQ[caso]}\nSMAPE={smape:.2f}, NRMSE={nrmse:.3f}", fontsize=10)

        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '01_scatter.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {ruta}")


def figura_02_barras(resumen_global):
    """Fig 2: 1×2 grouped bars (A vs B | C vs D), métricas MAPE/SMAPE/RMSE/NRMSE con valores encima.
    Escala log para A/B (errores grandes) vs C/D (errores pequeños)."""
    metricas = ['MAPE', 'SMAPE', 'RMSE', 'NRMSE']
    titulos_metricas = ['MAPE (%)', 'SMAPE (%)', 'RMSE', 'NRMSE']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for idx, (par, tit) in enumerate([(['caso_A', 'caso_B'], 'Original (A vs B) — escala log'),
                                       (['caso_C', 'caso_D'], 'Sintético (C vs D)')]):
        ax = axes[idx]
        x = np.arange(len(metricas))
        w = 0.35

        max_height = 0
        bars_list = []

        for j, c in enumerate(par):
            row = resumen_global[resumen_global['caso'] == c].iloc[0]
            vals = [row[f'{m}_mean'] for m in metricas]
            bars = ax.bar(x + j * w - w / 2, vals, w, label=ETIQ[c], color=COLORES[c], alpha=0.85)
            bars_list.append(bars)
            if vals:
                max_height = max(max_height, max(vals))

        for bars in bars_list:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height + 0.01 * max_height,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=8)

        if idx == 0:
            ax.set_yscale('log')
            ax.set_ylabel('Valor (escala log)')

        ax.set_xticks(x)
        ax.set_xticklabels(titulos_metricas, fontsize=9)
        ax.set_title(tit)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '02_barras.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {ruta}")


def figura_03_boxplot_nrmse():
    """Fig 3: 2×2 boxplots NRMSE por escenario (A, B, C, D)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, caso in zip(axes.ravel(), CASOS):
        df = pd.read_csv(os.path.join(DIR_F3, f'metricas_escenarios_{caso}.csv'))
        nrmse_vals = df['NRMSE'].values
        bp = ax.boxplot(nrmse_vals, patch_artist=True, widths=0.5, showfliers=True)
        bp['boxes'][0].set_facecolor(COLORES[caso])
        bp['boxes'][0].set_alpha(0.7)
        bp['medians'][0].set_color('black')
        bp['whiskers'][0].set_color('black')
        bp['whiskers'][1].set_color('black')
        bp['caps'][0].set_color('black')
        bp['caps'][1].set_color('black')

        ax.set_ylabel('NRMSE')
        ax.set_title(f"{ETIQ[caso]}\nmedia={np.mean(nrmse_vals):.4f}, std={np.std(nrmse_vals):.4f}")
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '03_boxplot_nrmse.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {ruta}")


def figura_04_desglose_formas(breakdown_formas):
    """Fig 4: 1×2 (SMAPE | NRMSE), C/D agrupados por 6 formas con valores encima."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    metricas = ['SMAPE', 'NRMSE']
    titulos = ['SMAPE (%)', 'NRMSE']

    for col, (met, titulo) in enumerate(zip(metricas, titulos)):
        ax = axes[col]
        x = np.arange(len(FORMAS))
        w = 0.35

        max_height = 0
        bars_list = []

        for j, caso in enumerate(['caso_C', 'caso_D']):
            vals = []
            for f, nombre in enumerate(FORMAS):
                row = breakdown_formas[(breakdown_formas['caso'] == caso) & (breakdown_formas['forma'] == nombre)]
                if len(row) > 0:
                    vals.append(row[f'{met}_mean'].values[0])
                else:
                    vals.append(0)
            bars = ax.bar(x + j * w - w / 2, vals, w, label=ETIQ[caso], color=COLORES[caso], alpha=0.85)
            bars_list.append(bars)
            if vals:
                max_height = max(max_height, max(vals))

        for bars in bars_list:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height + 0.01 * max_height,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(FORMAS, rotation=45, fontsize=8, ha='right')
        ax.set_ylabel(titulo)
        ax.set_title(f'{titulo} por forma geométrica')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '04_desglose_formas.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {ruta}")


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)
    print("=" * 60)
    print("FASE 4 NUEVA - VISUALIZACIÓN (4 FIGURAS)")
    print("=" * 60)

    # Cargar resumen global y breakdown formas
    resumen_global = pd.read_csv(os.path.join(DIR_F3, 'resumen_global.csv'))
    breakdown_formas = pd.read_csv(os.path.join(DIR_F3, 'breakdown_formas.csv'))

    print("\n1/4 Generando scatter plot...")
    datos = cargar_datos_para_scatter()
    figura_01_scatter(datos, resumen_global)

    print("\n2/4 Generando barras comparativas...")
    figura_02_barras(resumen_global)

    print("\n3/4 Generando boxplots NRMSE...")
    figura_03_boxplot_nrmse()

    print("\n4/4 Generando desglose por formas...")
    figura_04_desglose_formas(breakdown_formas)

    print(f"\n{'='*60}")
    print("FASE 4 NUEVA COMPLETA")
    print(f"4 figuras generadas en: {DIR_SALIDA}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()