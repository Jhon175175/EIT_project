#!/usr/bin/env python3
"""
run_metricas_normalizadas.py — SMAPE y NRMSE (metricas normalizadas) para los 4 casos.
Post-proceso SIN reentrenar: usa las predicciones de los modelos M1 (seed 30).

SMAPE = 100 * mean( |pred-real| / ((|pred|+|real|)/2) )
NRMSE = RMSE / (sigma_max - sigma_min) = RMSE / 99

Se reportan sobre el dominio COMPLETO (todos los elementos) y sobre el OBJETO
(solo sigma_real >= 40, mismo criterio que MAPE_objeto).

Uso (desde src/):
  ../.eitenv/bin/python pipeline/run_metricas_normalizadas.py
Salidas en pipeline/resultados_metricas_normalizadas/
"""
import os, json
import numpy as np
import pandas as pd

from eit_utils import (
    UMBRAL_OBJETO, SIGMA_MIN, SIGMA_MAX, N_SIGMA,
    FORMAS, FILAS_POR_FORMA,
)
from run_fase4_viz import cargar_predicciones, CASOS, SEMILLAS, ETIQ

DIR_SALIDA = 'pipeline/resultados_metricas_normalizadas'
RANGO_SIGMA = SIGMA_MAX - SIGMA_MIN  # 99


def smape(gt, pred):
    denom = (np.abs(pred) + np.abs(gt)) / 2.0
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(denom > 0, np.abs(pred - gt) / denom, np.nan)
    return np.nanmean(rel) * 100.0


def nrmse(gt, pred):
    return np.sqrt(np.mean((pred - gt) ** 2)) / RANGO_SIGMA


def metricas_escenario(gt, pred):
    """SMAPE y NRMSE por escenario (imagen test): completo y solo objeto."""
    out = {}
    out['smape_completo'] = smape(gt, pred)
    out['smape_objeto'] = smape(gt[gt >= UMBRAL_OBJETO], pred[gt >= UMBRAL_OBJETO]) \
        if np.sum(gt >= UMBRAL_OBJETO) > 0 else np.nan
    out['nrmse_completo'] = nrmse(gt, pred)
    obj_mask = gt >= UMBRAL_OBJETO
    out['nrmse_objeto'] = nrmse(gt[obj_mask], pred[obj_mask]) if obj_mask.sum() > 0 else np.nan
    return out


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)
    print("=" * 60)
    print("METRICAS NORMALIZADAS (SMAPE, NRMSE) - POST-PROCESO")
    print("=" * 60)
    semilla = SEMILLAS[0]
    print(f"Seed de referencia: {semilla}")

    resultados = cargar_predicciones(semilla)

    filas_resumen, filas_escenario = [], []
    for caso in CASOS:
        r = resultados[caso]
        gt, pred = r['gt'], r['pred']
        mets = [metricas_escenario(gt[i], pred[i]) for i in range(len(gt))]
        for i, m in enumerate(mets):
            filas_escenario.append({'caso': caso, 'escenario': i, **{k: float(v) for k, v in m.items()}})
        filas_resumen.append({
            'caso': caso, 'patron': ETIQ[caso].split(' (')[0],
            'fuente': 'Original' if caso in ('caso_A', 'caso_B') else 'Sintetico',
            'n_escenarios': len(gt),
            'rmse_global': round(float(np.sqrt(np.mean((pred - gt) ** 2))), 4),
            'smape_completo_media': round(float(np.nanmean([m['smape_completo'] for m in mets])), 3),
            'smape_completo_std': round(float(np.nanstd([m['smape_completo'] for m in mets])), 3),
            'smape_objeto_media': round(float(np.nanmean([m['smape_objeto'] for m in mets])), 3),
            'smape_objeto_std': round(float(np.nanstd([m['smape_objeto'] for m in mets])), 3),
            'nrmse_global_completo': round(float(np.sqrt(np.mean((pred - gt) ** 2)) / RANGO_SIGMA), 4),
            'nrmse_completo_media': round(float(np.nanmean([m['nrmse_completo'] for m in mets])), 4),
            'nrmse_completo_std': round(float(np.nanstd([m['nrmse_completo'] for m in mets])), 4),
            'nrmse_global_objeto': round(float(
                np.sqrt(np.mean((pred[gt >= UMBRAL_OBJETO] - gt[gt >= UMBRAL_OBJETO]) ** 2)) / RANGO_SIGMA), 4),
            'nrmse_objeto_media': round(float(np.nanmean([m['nrmse_objeto'] for m in mets])), 4),
            'nrmse_objeto_std': round(float(np.nanstd([m['nrmse_objeto'] for m in mets])), 4),
        })
        m = filas_resumen[-1]
        print(f"  {caso}: SMAPE_objeto = {m['smape_objeto_media']:.2f}±{m['smape_objeto_std']:.2f}%  "
              f"NRMSE_objeto = {m['nrmse_objeto_media']:.4f}±{m['nrmse_objeto_std']:.4f}")

    df_resumen = pd.DataFrame(filas_resumen)
    df_resumen.to_csv(f'{DIR_SALIDA}/resumen_metricas_normalizadas.csv', index=False)

    df_escenario = pd.DataFrame(filas_escenario)
    df_escenario.to_csv(f'{DIR_SALIDA}/metricas_por_escenario.csv', index=False)

    # Desglose por forma (C/D)
    filas_forma = []
    for caso in ('caso_C', 'caso_D'):
        r = resultados[caso]
        gt, pred = r['gt'], r['pred']
        forma_idx = r['idx_test'] // FILAS_POR_FORMA
        for f, nombre in enumerate(FORMAS):
            mask = forma_idx == f
            if mask.sum() == 0:
                continue
            mets = [metricas_escenario(gt[i], pred[i]) for i in np.where(mask)[0]]
            filas_forma.append({
                'caso': caso, 'forma': nombre, 'n_escenarios': int(mask.sum()),
                'smape_objeto_media': round(float(np.nanmean([m['smape_objeto'] for m in mets])), 3),
                'smape_objeto_std': round(float(np.nanstd([m['smape_objeto'] for m in mets])), 3),
                'nrmse_objeto_media': round(float(np.nanmean([m['nrmse_objeto'] for m in mets])), 4),
                'nrmse_objeto_std': round(float(np.nanstd([m['nrmse_objeto'] for m in mets])), 4),
            })
    df_forma = pd.DataFrame(filas_forma)
    df_forma.to_csv(f'{DIR_SALIDA}/metricas_normalizadas_por_forma.csv', index=False)

    print(f"\nGuardado en {DIR_SALIDA}/:")
    print("  resumen_metricas_normalizadas.csv")
    print("  metricas_por_escenario.csv")
    print("  metricas_normalizadas_por_forma.csv")


if __name__ == '__main__':
    main()
