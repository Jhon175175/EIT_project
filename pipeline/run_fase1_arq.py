#!/usr/bin/env python3
"""
run_fase1_arq.py — Busqueda de arquitectura (M1, M2, M3) sobre Caso A.
3 arquitecturas x 3 semillas (30,150,600) = 9 entrenamientos.
Seleccion por MAPE_objeto de VALIDACION (no test).
Tras elegir M_opt (decision humana), hace sanity-check de M_opt sobre
un subconjunto del Caso C.

Uso (desde src/):
  ../.eitenv/bin/python pipeline/run_fase1_arq.py
Salidas en pipeline/resultados_fase1/
"""
import os, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from eit_utils import (
    cargar_caso_A, cargar_caso_C, construir_entradas_432,
    scale_sigma, unscale_sigma, split_fijo_paper,
    make_loader, entrenar, predecir, calcular_metricas,
)

DIR_SALIDA = 'pipeline/resultados_fase1'
SEMILLAS = [30, 150, 600]
BATCH_SIZE = 32
NUM_EPOCAS = 250
LR_INICIAL = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE_SCH = 10
FACTOR_SCH = 0.1
MIN_LR = 1e-6

# Sanity-check en C: primeras 20000 filas (1 forma), 30 epocas
SANITY_N_FILAS = 20000
SANITY_EPOCAS = 30


# ---------- Arquitecturas (ReLU en capas y salida) ----------
def arq_m1(input_dim, output_dim=844):
    return nn.Sequential(
        nn.Linear(input_dim, 512), nn.ReLU(),
        nn.Linear(512, 1024), nn.ReLU(),
        nn.Linear(1024, 1024), nn.ReLU(),
        nn.Linear(1024, output_dim), nn.ReLU(),
    )

def arq_m2(input_dim, output_dim=844):
    return nn.Sequential(
        nn.Linear(input_dim, 1024), nn.ReLU(),
        nn.Linear(1024, 2048), nn.ReLU(),
        nn.Linear(2048, 2048), nn.ReLU(),
        nn.Linear(2048, output_dim), nn.ReLU(),
    )

def arq_m3(input_dim, output_dim=844):
    return nn.Sequential(
        nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(512, 1024), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(1024, output_dim), nn.ReLU(),
    )

ARQUITECTURAS = {'M1': arq_m1, 'M2': arq_m2, 'M3': arq_m3}


def entrenar_y_metricas(arq_fn, X_train, X_val, X_test, Y_train, Y_val, gt_test, semilla):
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    modelo = arq_fn(X_train.shape[1])
    criterio = nn.MSELoss()
    optimizador = optim.AdamW(modelo.parameters(), lr=LR_INICIAL, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, 'min', factor=FACTOR_SCH, patience=PATIENCE_SCH, min_lr=MIN_LR)

    train_loader = make_loader(X_train, Y_train, shuffle=True, batch_size=BATCH_SIZE)
    val_loader = make_loader(X_val, Y_val, shuffle=False, batch_size=BATCH_SIZE)

    hist_train, hist_val, hist_lr = entrenar(
        modelo, train_loader, val_loader, optimizador, scheduler, criterio, NUM_EPOCAS)

    val_loss_final = float(hist_val[-1])
    epoca_mejor = int(np.argmin(hist_val) + 1)
    mejor_val_loss = float(min(hist_val))

    pred_test = predecir(modelo, X_test)
    met_test = calcular_metricas(gt_test, pred_test)

    # MAPE_objeto de VALIDACION (criterio de seleccion) usando sigma fisicas
    pred_val = predecir(modelo, X_val)
    gt_val = unscale_sigma(Y_val)
    met_val = calcular_metricas(gt_val, pred_val)

    return {
        'mejor_val_loss': mejor_val_loss,
        'epoca_mejor_val': epoca_mejor,
        'val_loss_final': val_loss_final,
        'metricas_val': met_val,
        'metricas_test': met_test,
    }


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)
    t0 = time.time()
    print("=" * 60)
    print("FASE 1 - BUSQUEDA DE ARQUITECTURA (M1-M3) SOBRE CASO A")
    print("=" * 60)

    # Cargar Caso A y features
    print("Cargando Caso A...")
    volt_A, sig_A = cargar_caso_A()
    X_A = construir_entradas_432(volt_A)
    idx_tr, idx_val, idx_te = split_fijo_paper(len(X_A))
    X_train, X_val, X_test = X_A[idx_tr], X_A[idx_val], X_A[idx_te]
    Y_train = scale_sigma(sig_A[idx_tr])
    Y_val = scale_sigma(sig_A[idx_val])
    gt_test = sig_A[idx_te]

    print(f"  Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

    todos = {}
    for nombre, arq_fn in ARQUITECTURAS.items():
        for semilla in SEMILLAS:
            key = f"{nombre}_seed{semilla}"
            print(f"\n--- {key} ---")
            r = entrenar_y_metricas(arq_fn, X_train, X_val, X_test,
                                    Y_train, Y_val, gt_test, semilla)
            r['arquitectura'] = nombre
            r['semilla'] = semilla
            todos[key] = r
            print(f"  val MAPE_objeto={r['metricas_val']['mape_media']:.2f}%  "
                  f"test MAPE_objeto={r['metricas_test']['mape_media']:.2f}%  "
                  f"mejor val loss={r['mejor_val_loss']:.6f} (ep {r['epoca_mejor_val']})")

            exp = dict(r)
            with open(os.path.join(DIR_SALIDA, f"experimento_{key}.json"), 'w') as f:
                json.dump(exp, f, indent=2)

    # Resumen por arquitectura (val MAPE_objeto promedio)
    import pandas as pd
    print("\n" + "=" * 60)
    print("RESUMEN POR ARQUITECTURA (val MAPE_objeto %, media±std sobre 3 seeds)")
    print("=" * 60)
    resumen = []
    for nombre in ARQUITECTURAS:
        mapes_val = [todos[f"{nombre}_seed{s}"]['metricas_val']['mape_media'] for s in SEMILLAS]
        mapes_test = [todos[f"{nombre}_seed{s}"]['metricas_test']['mape_media'] for s in SEMILLAS]
        fila = {
            'arquitectura': nombre,
            'validacion_mape_media': round(float(np.mean(mapes_val)), 3),
            'validacion_mape_std': round(float(np.std(mapes_val)), 3),
            'test_mape_media': round(float(np.mean(mapes_test)), 3),
            'test_mape_std': round(float(np.std(mapes_test)), 3),
        }
        resumen.append(fila)
        print(f"  {nombre}: val MAPE_objeto = {np.mean(mapes_val):.2f}±{np.std(mapes_val):.2f}%  "
              f"(test = {np.mean(mapes_test):.2f}±{np.std(mapes_test):.2f}%)")

    df = pd.DataFrame(resumen)
    df = df.sort_values('validacion_mape_media')
    df.to_csv(os.path.join(DIR_SALIDA, 'resumen_arquitecturas.csv'), index=False)
    print(f"\nGuardado resumen: {DIR_SALIDA}/resumen_arquitecturas.csv")

    # Sanity-check en C (M_opt = mejor val MAPE de resumen)
    m_opt = df.iloc[0]['arquitectura']
    print(f"\n===== SANITY-CHECK en Caso C con {m_opt} =====")
    sanity(m_opt)

    print(f"\nTiempo total: {(time.time()-t0)/60:.1f} min")
    print("FASE 1 COMPLETA. Revisar resumen_arquitecturas.csv y sanity_check_C.json")
    print("  -> La decision de M_opt es del humano. FASE 2 NO se ejecuta hasta aprobacion.")


def sanity(nombre_arq):
    print(f"  Cargando subconjunto de Caso C ({SANITY_N_FILAS} filas, {SANITY_EPOCAS} epocas)...")
    volt_C, sig_C = cargar_caso_C(n_filas=SANITY_N_FILAS)
    X_C = construir_entradas_432(volt_C)
    Y_C = scale_sigma(sig_C)

    semilla = 30
    torch.manual_seed(semilla); np.random.seed(semilla)
    n = len(X_C)
    n_val = int(n * 0.15)
    n_test = int(n * 0.15)
    idx = np.arange(n)
    rng = np.random.RandomState(semilla)
    rng.shuffle(idx)
    X_te, Y_te = X_C[idx[:n_test]], Y_C[idx[:n_test]]
    X_va, Y_va = X_C[idx[n_test:n_test+n_val]], Y_C[idx[n_test:n_test+n_val]]
    X_tr, Y_tr = X_C[idx[n_test+n_val:]], Y_C[idx[n_test+n_val:]]

    arq_fn = ARQUITECTURAS[nombre_arq]
    modelo = arq_fn(X_tr.shape[1])
    criterio = nn.MSELoss()
    optimizador = optim.AdamW(modelo.parameters(), lr=LR_INICIAL, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, 'min', factor=FACTOR_SCH, patience=PATIENCE_SCH, min_lr=MIN_LR)
    tr_loader = make_loader(X_tr, Y_tr, shuffle=True, batch_size=BATCH_SIZE)
    va_loader = make_loader(X_va, Y_va, shuffle=False, batch_size=BATCH_SIZE)

    hist_tr, hist_va, _ = entrenar(modelo, tr_loader, va_loader, optimizador, scheduler, criterio,
                                   n_epocas=SANITY_EPOCAS)
    gt_test = unscale_sigma(Y_te)
    pred_test = predecir(modelo, X_te)
    met = calcular_metricas(gt_test, pred_test)

    sanity_result = {
        'arquitectura': nombre_arq,
        'n_filas': SANITY_N_FILAS,
        'n_epocas': SANITY_EPOCAS,
        'semilla': semilla,
        'val_loss_primeras': hist_va[0],
        'val_loss_final': hist_va[-1],
        'val_loss_decreciente': hist_va[-1] < hist_va[0],
        'metricas_test': met,
    }
    with open(os.path.join(DIR_SALIDA, 'sanity_check_C.json'), 'w') as f:
        json.dump(sanity_result, f, indent=2)
    print(f"  val loss: {hist_va[0]:.6f} -> {hist_va[-1]:.6f} (decreciente={sanity_result['val_loss_decreciente']})")
    print(f"  test MAPE_objeto en C: {met['mape_media']:.2f}%")
    print(f"  Guardado: {DIR_SALIDA}/sanity_check_C.json")


if __name__ == '__main__':
    main()