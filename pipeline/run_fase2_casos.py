#!/usr/bin/env python3
"""
run_fase2_casos.py — Entrenar A/B/C/D con la arquitectura M_opt (M1).
4 casos x 1 semilla (30) = 4 entrenamientos.

Caso A (432V, split fijo paper), Caso B (337 feat, split fijo paper),
Caso C (432V, estratificado por geometria), Caso D (337 feat, estratificado).

Uso (desde src/):
  ../.eitenv/bin/python pipeline/run_fase2_casos.py
Salidas en pipeline/resultados_fase2/
"""
import os, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from eit_utils import (
    cargar_y_preparar, scale_sigma, unscale_sigma,
    split_fijo_paper, split_estratificado, escalar_momentos,
    make_loader, entrenar, predecir, calcular_metricas,
)

DIR_SALIDA = 'pipeline/resultados_fase2'
SEMILLAS = [30]
BATCH_SIZE = 32
NUM_EPOCAS = 250
LR_INICIAL = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE_SCH = 10
FACTOR_SCH = 0.1
MIN_LR = 1e-6

CASOS = ['caso_A', 'caso_B', 'caso_C', 'caso_D']
CASO_FEAT337 = ('caso_B', 'caso_D')   # usan features 337 + escalado de momentos


def arq_m1(input_dim, output_dim=844):
    return nn.Sequential(
        nn.Linear(input_dim, 512), nn.ReLU(),
        nn.Linear(512, 1024), nn.ReLU(),
        nn.Linear(1024, 1024), nn.ReLU(),
        nn.Linear(1024, output_dim), nn.ReLU(),
    )


def preparar_caso(caso, semilla):
    print(f"  Cargando y preparando {caso}...")
    X, sig = cargar_y_preparar(caso)

    if caso in ('caso_A', 'caso_B'):
        idx_tr, idx_val, idx_te = split_fijo_paper(len(X))
    else:
        idx_tr, idx_val, idx_te = split_estratificado(len(X), semilla)

    X_train, X_val, X_test = X[idx_tr], X[idx_val], X[idx_te]
    Y_train = scale_sigma(sig[idx_tr])
    Y_val = scale_sigma(sig[idx_val])
    gt_test = sig[idx_te]

    if caso in CASO_FEAT337:
        X_train, X_val, X_test = escalar_momentos(X_train, X_val, X_test)

    return X_train, X_val, X_test, Y_train, Y_val, gt_test, idx_tr, idx_val, idx_te


def entrenar_caso(caso, semilla):
    X_train, X_val, X_test, Y_train, Y_val, gt_test, idx_tr, idx_val, idx_te = preparar_caso(caso, semilla)

    torch.manual_seed(semilla)
    np.random.seed(semilla)
    modelo = arq_m1(X_train.shape[1])
    criterio = nn.MSELoss()
    optimizador = optim.AdamW(modelo.parameters(), lr=LR_INICIAL, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, 'min', factor=FACTOR_SCH, patience=PATIENCE_SCH, min_lr=MIN_LR)

    train_loader = make_loader(X_train, Y_train, shuffle=True, batch_size=BATCH_SIZE)
    val_loader = make_loader(X_val, Y_val, shuffle=False, batch_size=BATCH_SIZE)

    print(f"  Entrenando ({X_train.shape[0]} train, {X_val.shape[0]} val, {X_test.shape[0]} test)...")
    t0 = time.time()
    hist_train, hist_val, hist_lr = entrenar(
        modelo, train_loader, val_loader, optimizador, scheduler, criterio, NUM_EPOCAS)
    t_ent = (time.time() - t0) / 60

    epoca_mejor = int(np.argmin(hist_val) + 1)
    mejor_val_loss = float(min(hist_val))

    pred_test = predecir(modelo, X_test)
    met_test = calcular_metricas(gt_test, pred_test)

    return {
        'caso': caso, 'semilla': semilla, 'arquitectura': 'M1',
        'n_train': len(X_train), 'n_val': len(X_val), 'n_test': len(X_test),
        'input_dim': X_train.shape[1],
        'mejor_val_loss': mejor_val_loss, 'epoca_mejor_val': epoca_mejor,
        'tiempo_train_min': round(t_ent, 2),
        'metricas_test': met_test,
        'modelo': modelo,
        'idx_train': idx_tr, 'idx_val': idx_val, 'idx_test': idx_te,
    }


def main():
    os.makedirs(DIR_SALIDA, exist_ok=True)
    t0 = time.time()
    print("=" * 60)
    print("FASE 2 - ENTRENAR A/B/C/D CON M1 (M_opt)")
    print("=" * 60)
    print(f"Casos   : {CASOS}")
    print(f"Semillas: {SEMILLAS}")
    print(f"Total   : {len(CASOS) * len(SEMILLAS)} experimentos")

    resumen = []
    splits_info = {}
    for caso in CASOS:
        for semilla in SEMILLAS:
            key = f"{caso}_M1_seed{semilla}"
            print(f"\n{'='*60}")
            print(f"--- {key} ---")
            print(f"{'='*60}")
            r = entrenar_caso(caso, semilla)
            met = r['metricas_test']
            print(f"  Test -> MAPE={met['mape_media']:.2f}%  RMSE={met['rmse']:.4f}  "
                  f"MAE={met['mae']:.4f}  R2={met['r2']:.4f}  Acc={met['accuracy']:.2f}%  "
                  f"Kappa={met['kappa']:.3f}")
            print(f"  Mejor val loss={r['mejor_val_loss']:.6f} (ep {r['epoca_mejor_val']})  "
                  f"Tiempo={r['tiempo_train_min']:.1f} min")

            # Guardar modelo + JSON
            torch.save(r['modelo'].state_dict(),
                       os.path.join(DIR_SALIDA, f"modelo_{key}.pth"))
            exp = {k: v for k, v in r.items() if k not in ('modelo', 'idx_train', 'idx_val', 'idx_test')}
            with open(os.path.join(DIR_SALIDA, f"experimento_{key}.json"), 'w') as f:
                json.dump(exp, f, indent=2)

            # Guardar indices para indices_splits.txt
            splits_info[key] = {
                'train': r['idx_train'].tolist(),
                'val': r['idx_val'].tolist(),
                'test': r['idx_test'].tolist(),
            }

            resumen.append(exp)
            print(f"  Guardado: {key}")

    # Escribir indices_splits.txt
    with open(os.path.join(DIR_SALIDA, 'indices_splits.txt'), 'w') as f:
        for key, idxs in splits_info.items():
            f.write(f"{key}: train={idxs['train']}, val={idxs['val']}, test={idxs['test']}\n")
    print(f"\nGuardado: indices_splits.txt")

    # Resumen por caso (media±std)
    import pandas as pd
    print(f"\n{'='*60}")
    print("RESUMEN POR CASO (media±std sobre 3 seeds)")
    print(f"{'='*60}")
    filas = []
    for caso in CASOS:
        exps = [e for e in resumen if e['caso'] == caso]
        if not exps:
            continue
        mapes = [e['metricas_test']['mape_media'] for e in exps]
        rmses = [e['metricas_test']['rmse'] for e in exps]
        maes = [e['metricas_test']['mae'] for e in exps]
        r2s = [e['metricas_test']['r2'] for e in exps]
        accs = [e['metricas_test']['accuracy'] for e in exps]
        kappas = [e['metricas_test']['kappa'] for e in exps]
        patron = 'Adj+Mono' if caso in ('caso_A', 'caso_C') else 'Custom'
        fuente = 'Original' if caso in ('caso_A', 'caso_B') else 'Sintetico'
        filas.append({
            'caso': caso, 'patron': patron, 'fuente': fuente,
            'MAPE_%': f"{np.mean(mapes):.2f}±{np.std(mapes):.2f}",
            'RMSE': f"{np.mean(rmses):.4f}±{np.std(rmses):.4f}",
            'MAE': f"{np.mean(maes):.4f}±{np.std(maes):.4f}",
            'R2': f"{np.mean(r2s):.4f}±{np.std(r2s):.4f}",
            'Acc_%': f"{np.mean(accs):.2f}±{np.std(accs):.2f}",
            'Kappa': f"{np.mean(kappas):.3f}±{np.std(kappas):.3f}",
        })
        print(f"  {caso:>7} ({patron}, {fuente}): MAPE={np.mean(mapes):.2f}%  "
              f"RMSE={np.mean(rmses):.4f}  Acc={np.mean(accs):.2f}%  Kappa={np.mean(kappas):.3f}")

    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(DIR_SALIDA, 'resumen_casos.csv'), index=False)
    print(f"\nGuardado resumen: {DIR_SALIDA}/resumen_casos.csv")

    print(f"\n{'='*60}")
    print(f"FASE 2 COMPLETA: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Tiempo total: {(time.time()-t0)/60:.1f} min")
    print(f"Resultados: {DIR_SALIDA}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()