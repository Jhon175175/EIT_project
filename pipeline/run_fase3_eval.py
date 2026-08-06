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


def metricas_medias(lista_met):
    """Media±std de cada métrica sobre varias semillas."""
    keys = ['rmse', 'mae', 'mape_media', 'accuracy', 'kappa']
    out = {}
    for k in keys:
        v = np.array([m[k] for m in lista_met])
        out[k] = (float(np.mean(v)), float(np.std(v)))
    return out


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)
    print("=" * 60)
    print("FASE 3 - EVALUACION GENERAL + DESGLOSE POR FORMA")
    print("=" * 60)

    filas_gral, filas_forma, preds_por_caso = [], [], {}
    verif_fase2 = []

    for caso in CASOS:
        mets = []
        for semilla in SEMILLAS:
            met, idx_te, gt, pred = evaluar_caso(caso, semilla)
            mets.append(met)
            filas_gral.append({
                'caso': caso, 'semilla': semilla,
                'rmse': met['rmse'], 'mae': met['mae'],
                'mape_media': met['mape_media'], 'mape_std': met['mape_std'],
                'accuracy': met['accuracy'], 'kappa': met['kappa'],
            })
            # Verificacion contra JSON de Fase 2 (test)
            exp = json.load(open(f'{DIR_F2}/experimento_{caso}_M1_seed{semilla}.json'))
            exp_met = exp['metricas_test']
            verif_fase2.append({
                'caso': caso, 'semilla': semilla,
                'mape_fase2': exp_met['mape_media'],
                'mape_fase3': met['mape_media'],
                'rmse_fase2': exp_met['rmse'],
                'rmse_fase3': met['rmse'],
                'diff_mape': abs(met['mape_media'] - exp_met['mape_media']),
                'diff_rmse': abs(met['rmse'] - exp_met['rmse']),
            })
            if caso in ('caso_C', 'caso_D'):
                preds_por_caso[(caso, semilla)] = (idx_te, gt, pred)

        # Resumen por caso (media±std)
        mm = metricas_medias(mets)
        print(f"  {caso}: MAPE_objeto = {mm['mape_media'][0]:.2f}±{mm['mape_media'][1]:.2f}%  "
              f"RMSE = {mm['rmse'][0]:.4f}±{mm['rmse'][1]:.4f}  "
              f"Acc = {mm['accuracy'][0]:.2f}±{mm['accuracy'][1]:.2f}%  "
              f"Kappa = {mm['kappa'][0]:.3f}±{mm['kappa'][1]:.3f}")

    df_gral = pd.DataFrame(filas_gral)
    df_gral.to_csv(f'{DIR_SALIDA}/evaluacion_general.csv', index=False)

    df_verif = pd.DataFrame(verif_fase2)
    df_verif.to_csv(f'{DIR_SALIDA}/verificacion_vs_fase2.csv', index=False)
    if df_verif['diff_mape'].max() > 0.5 or df_verif['diff_rmse'].max() > 0.1:
        print("  !!! DIFERENCIAS CON FASE 2: revisar features/repro. Ver verificacion_vs_fase2.csv")

    # Desglose por forma en C/D
    for caso in ('caso_C', 'caso_D'):
        for semilla in SEMILLAS:
            idx_te, gt, pred = preds_por_caso[(caso, semilla)]
            forma_idx = idx_te // FILAS_POR_FORMA  # 0..5
            for f, nombre in enumerate(FORMAS):
                mask = forma_idx == f
                if mask.sum() == 0:
                    continue
                met = calcular_metricas(gt[mask], pred[mask])
                filas_forma.append({
                    'caso': caso, 'forma': nombre, 'semilla': semilla,
                    'n_test': int(mask.sum()),
                    'rmse': met['rmse'], 'mae': met['mae'],
                    'mape_media': met['mape_media'], 'mape_std': met['mape_std'],
                    'accuracy': met['accuracy'], 'kappa': met['kappa'],
                })

    df_forma = pd.DataFrame(filas_forma)
    df_forma.to_csv(f'{DIR_SALIDA}/desglose_formas.csv', index=False)

    # Resumen por forma (media±std sobre semillas) — derivado de desglose_formas.csv
    df_forma_agrup = df_forma.groupby(['caso', 'forma'])[['mape_media', 'rmse', 'accuracy', 'kappa']].agg(['mean', 'std']).round(3)
    df_forma_agrup.columns = ['_'.join(c) for c in df_forma_agrup.columns]
    df_forma_agrup.to_csv(f'{DIR_SALIDA}/desglose_formas_resumen.csv')
    print("\n--- MAPE_objeto por forma (media±std sobre 3 seeds) ---")
    print(df_forma_agrup.to_string())

    # Comparaciones A<->C, B<->D, A<->B, C<->D
    print("\n--- Comparaciones (media sobre 3 seeds) ---")
    mape_caso = {}
    for caso in CASOS:
        sub = df_gral[df_gral['caso'] == caso]
        mape_caso[caso] = (float(sub['mape_media'].mean()), float(sub['mape_media'].std()))

    pares = [('caso_A', 'caso_C', 'mismo patron, distinta fuente'),
             ('caso_B', 'caso_D', 'mismo patron, distinta fuente'),
             ('caso_A', 'caso_B', 'mismo fuente, distinto patron'),
             ('caso_C', 'caso_D', 'mismo fuente, distinto patron')]
    filas_comp = []
    for c1, c2, desc in pares:
        filas_comp.append({'par': f'{c1}_vs_{c2}', 'descripcion': desc,
                           'mape_c1': f"{mape_caso[c1][0]:.2f}±{mape_caso[c1][1]:.2f}",
                           'mape_c2': f"{mape_caso[c2][0]:.2f}±{mape_caso[c2][1]:.2f}",
                           'delta': round(mape_caso[c1][0] - mape_caso[c2][0], 2)})
        print(f"  {c1} vs {c2}: {mape_caso[c1][0]:.2f}±{mape_caso[c1][1]:.2f}%  vs  "
              f"{mape_caso[c2][0]:.2f}±{mape_caso[c2][1]:.2f}%  (delta {mape_caso[c1][0]-mape_caso[c2][0]:+.2f})")

    pd.DataFrame(filas_comp).to_csv(f'{DIR_SALIDA}/comparaciones.csv', index=False)
    print(f"\nGuardado en {DIR_SALIDA}/: evaluacion_general.csv, desglose_formas.csv, "
          f"desglose_formas_resumen.csv, comparaciones.csv, verificacion_vs_fase2.csv")


if __name__ == '__main__':
    main()

