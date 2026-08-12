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


def mape_por_muestra(gt, pred):
    """MAPE_objeto por imagen test: solo elementos con sigma_real>=40."""
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(gt >= UMBRAL_OBJETO,
                       np.abs(pred - gt) / (gt + 1e-12) * 100, np.nan)
    cuen = np.sum(~np.isnan(rel), axis=1)
    suma = np.nansum(rel, axis=1)
    out = np.full(gt.shape[0], np.nan)
    m = cuen > 0
    out[m] = suma[m] / cuen[m]
    return out


def rmse_elemental(gt, pred):
    return np.sqrt(np.mean((pred - gt) ** 2, axis=0))


def smape_muestra(gt, pred):
    """SMAPE por imagen: media de |pred-real|/((|pred|+|real|)/2) sobre sigma_real>=40."""
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = (np.abs(pred) + np.abs(gt)) / 2.0
        rel = np.where((denom > 0) & (gt >= UMBRAL_OBJETO),
                       np.abs(pred - gt) / denom, np.nan)
    cuen = np.sum(~np.isnan(rel), axis=1)
    suma = np.nansum(rel, axis=1)
    out = np.full(gt.shape[0], np.nan)
    m = cuen > 0
    out[m] = suma[m] / cuen[m] * 100.0
    return out


def nrmse_muestra(gt, pred):
    """NRMSE por imagen sobre sigma_real>=40: RMSE_objeto / (sigma_max-sigma_min)."""
    rango = SIGMA_MAX - SIGMA_MIN
    out = np.full(gt.shape[0], np.nan)
    for i in range(gt.shape[0]):
        mask = gt[i] >= UMBRAL_OBJETO
        if mask.sum() > 0:
            out[i] = np.sqrt(np.mean((pred[i, mask] - gt[i, mask]) ** 2)) / rango
    return out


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
            'mape_muestra': mape_por_muestra(gt, pred),
            'smape_muestra': smape_muestra(gt, pred),
            'nrmse_muestra': nrmse_muestra(gt, pred),
            'rmse_elemental': rmse_elemental(gt, pred),
            'bin_gt': (gt >= UMBRAL_OBJETO).ravel(),
            'bin_pred': (pred >= UMBRAL_OBJETO).ravel(),
            'cm': confusion_matrix((gt >= UMBRAL_OBJETO).ravel(),
                                   (pred >= UMBRAL_OBJETO).ravel()),
            'idx_test': idx_te,
            'n_objeto': (gt >= UMBRAL_OBJETO).sum(axis=0),   # activaciones por elemento
            'n_img': len(gt),
        }
    return out


def grafico_scatter(resultados):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, caso in zip(axes.ravel(), CASOS):
        r = resultados[caso]
        gt_all, pred_all = r['gt'].ravel(), r['pred'].ravel()
        hb = ax.hexbin(gt_all, pred_all, gridsize=60, cmap='Blues', bins='log',
                       mincnt=1, alpha=0.8)
        lim = [0, 110]; ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.5)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel('σ real (S/m)'); ax.set_ylabel('σ pred (S/m)')
        ax.set_title(f"{ETIQ[caso]}  (ρ={np.corrcoef(gt_all, pred_all)[0,1]:.3f})", fontsize=10)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        plt.colorbar(hb, ax=ax, label='log10(n)', fraction=0.05)
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '01_scatter_pred_vs_true.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def grafico_mesh(resultados):
    nodos = sio.loadmat(os.path.join(DIR_MALLA, 'nodos_mesh.mat'))
    elems = sio.loadmat(os.path.join(DIR_MALLA, 'elems_mesh.mat'))['elems'] - 1
    nodos_xy = nodos['nodes']
    triang = tri.Triangulation(nodos_xy[:, 0], nodos_xy[:, 1], elems)
    umbral_freq = 0.05  # minimo fraccion de imagenes donde el elemento es objeto
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, caso in zip(axes.ravel(), CASOS):
        r = resultados[caso]
        me = r['mape_elemental'].copy()
        freq = r['n_objeto'] / r['n_img']
        # Elementos con poca evidencia (rara vez objeto) -> gris, no conteo de error
        me[freq[~np.isnan(freq)] < umbral_freq] = np.nan
        tcf = ax.tripcolor(triang, me, shading='flat', cmap='RdYlGn_r', vmin=0, vmax=50)
        tcf.cmap.set_bad('0.85')  # gris: sin evidencia suficiente
        ax.triplot(triang, 'k-', lw=0.15, alpha=0.3)
        n_mostrados = int(np.sum(~np.isnan(me)))
        ax.set_title(f"{ETIQ[caso]}\nMAPE medio = {np.nanmean(me):.1f}% "
                     f"({n_mostrados}/844 elems. con evidencia)", fontsize=9)
        ax.set_aspect('equal'); ax.axis('off')
        plt.colorbar(tcf, ax=ax, fraction=0.05, label='MAPE (%)')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '02_mapa_error_mesh.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def calc_metric(r):
    met = calcular_metricas(r['gt'], r['pred'])
    smape = np.nanmean(smape_muestra(r['gt'], r['pred']))
    nrmse = np.nanmean(nrmse_muestra(r['gt'], r['pred']))
    return [met['mape_media'], met['rmse'], met['mae'], met['r2'], met['accuracy'], met['kappa'],
            smape, nrmse]


def grafico_barras(resultados):
    metricas = ['MAPE (%)', 'SMAPE (%)', 'RMSE', 'NRMSE', 'MAE', 'R²', 'Acc (%)', 'κ']
    vals = {c: calc_metric(resultados[c]) for c in CASOS}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for idx, (par, tit) in enumerate([(['caso_A', 'caso_B'], 'Original (A vs B)'),
                                       (['caso_C', 'caso_D'], 'Sintético (C vs D)')]):
        ax = axes[idx]
        x = np.arange(len(metricas)); w = 0.35
        for j, c in enumerate(par):
            ax.bar(x + j * w - w / 2, vals[c], w, label=ETIQ[c], color=COLORES[c])
        ax.set_xticks(x); ax.set_xticklabels(metricas, fontsize=8)
        ax.set_title(tit); ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '03_barras_comparativas.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def grafico_distribucion(resultados):
    fig, ax = plt.subplots(figsize=(10, 5))
    data, pos = [], []
    for i, c in enumerate(CASOS):
        m = resultados[c]['mape_muestra']
        m = m[~np.isnan(m)]
        data.append(m); pos.append(i)
    bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True, showfliers=True)
    for patch, c in zip(bp['boxes'], CASOS):
        patch.set_facecolor(COLORES[c]); patch.set_alpha(0.7)
    ax.set_xticks(pos)
    ax.set_xticklabels([ETIQ[c] for c in CASOS], fontsize=8)
    ax.set_ylabel('MAPE objeto por imagen (%)'); ax.grid(True, alpha=0.3, axis='y')
    ax.set_title('Distribución de MAPE_objeto por imagen test')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '04_distribucion_mape.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def grafico_confusion(resultados):
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, c in zip(axes.ravel(), CASOS):
        disp = ConfusionMatrixDisplay(resultados[c]['cm'], display_labels=['Fondo', 'Objeto'])
        disp.plot(ax=ax, colorbar=False, cmap='Blues', values_format='d')
        ax.set_title(ETIQ[c], fontsize=9)
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '05_matriz_confusion.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def grafico_desglose_formas(resultados):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for col, caso in enumerate(['caso_C', 'caso_D']):
        r = resultados[caso]
        forma_of = r['idx_test'] // FILAS_POR_FORMA
        medidas = []
        for f, nombre in enumerate(FORMAS):
            mask = forma_of == f
            if mask.sum() == 0:
                medidas.append(np.nan); continue
            arr = np.abs(r['pred'][mask] - r['gt'][mask])
            arr_rel = np.where(r['gt'][mask] >= UMBRAL_OBJETO,
                               arr / (r['gt'][mask] + 1e-12) * 100, np.nan)
            medidas.append(np.nanmean(arr_rel))
        ax[col].bar(np.arange(len(FORMAS)), medidas, color=COLORES[caso], alpha=0.85)
        ax[col].set_xticks(np.arange(len(FORMAS)))
        ax[col].set_xticklabels(FORMAS, rotation=45, fontsize=8)
        ax[col].set_ylabel('MAPE (%)'); ax[col].set_title(ETIQ[caso])
        ax[col].grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '06_desglose_formas.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def grafico_desglose_formas_normalizadas(resultados):
    """Figura 07: SMAPE y NRMSE por forma geométrica en C y D."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for col, (metrica, sufijo) in enumerate([('smape_muestra', 'SMAPE (%)'),
                                              ('nrmse_muestra', 'NRMSE')]):
        ax = axes[col]
        x = np.arange(len(FORMAS)); w = 0.35
        for j, caso in enumerate(['caso_C', 'caso_D']):
            r = resultados[caso]
            forma_of = r['idx_test'] // FILAS_POR_FORMA
            medidas = []
            for f in range(len(FORMAS)):
                mask = forma_of == f
                arr = r[metrica][mask]
                arr = arr[~np.isnan(arr)]
                medidas.append(np.mean(arr) if arr.size > 0 else np.nan)
            ax.bar(x + j * w - w / 2, medidas, w, label=ETIQ[caso],
                   color=COLORES[caso], alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(FORMAS, rotation=45, fontsize=8)
        ax.set_ylabel(sufijo); ax.set_title(f'{sufijo} por forma')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '07_desglose_smape_nrmse.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")


def main():
    import os
    os.makedirs(DIR_SALIDA, exist_ok=True)
    print("=" * 60)
    print("FASE 4 - VISUALIZACIÓN DE RESULTADOS EIT")
    print("=" * 60)
    semilla = SEMILLAS[0]
    print(f"Seed de referencia: {semilla}")
    resultados = cargar_predicciones(semilla)
    grafico_scatter(resultados)
    grafico_mesh(resultados)
    grafico_barras(resultados)
    grafico_distribucion(resultados)
    grafico_confusion(resultados)
    grafico_desglose_formas(resultados)
    grafico_desglose_formas_normalizadas(resultados)
    print(f"\n7 figuras generadas en: {DIR_SALIDA}/")


if __name__ == '__main__':
    main()