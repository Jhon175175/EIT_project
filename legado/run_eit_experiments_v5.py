#!/usr/bin/env python3
"""
run_eit_experiments_v5.py
=========================
Entrena M1 por forma individual sobre ambos patrones (432V y 337 feat).
5 formas: filiforme, concave, star, dominant, near_boundary
2 patrones: Adjacent+Mono (432V) y Custom (208V + momentos)
2 semillas: 30, 150

Salidas en ./resultados_experimentos_fase5/
"""

import os, json, time
import numpy as np
import pandas as pd
import scipy.stats as stats
from collections import defaultdict
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, cohen_kappa_score,
)
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# =============================================================================
#  CONFIG
# =============================================================================
DIR_RESULTADOS = './resultados_experimentos_fase5'
SEMILLAS = [30, 150]

BATCH_SIZE   = 32
NUM_EPOCAS   = 250
LR_INICIAL   = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE_SCH = 10
FACTOR_SCH   = 0.1
MIN_LR       = 1e-6

N_VOLTAJES_208 = 208
N_ENTRADA_208  = 209
N_VOLTAJES_432 = 432
N_SIGMA        = 844
SIGMA_MIN      = 1.0
SIGMA_MAX      = 100.0
UMBRAL_OBJETO  = 40.0
TEST_SIZE      = 0.15
VAL_SIZE       = 0.15

# Formas: nombre -> (fila_inicio, fila_fin) en los CSVs de 120k filas
FORMAS = {
    'filiforme':     (0,      20000),
    'concave':       (20000,  40000),
    'star':          (40000,  60000),
    'dominant':      (60000,  80000),
    'near_boundary': (80000,  100000),
}

PATRONES = {
    'adj_mono': {
        'ruta': 'comparison/new_DBs/v41_objs_todos_432V_adj_mono.csv',
        'tipo': 'raw432', 'header': False,
    },
    'custom': {
        'ruta': 'comparison/new_DBs/v41_objs_todos_208V_500_40.csv',
        'tipo': 'momentos337', 'header': True,
    },
}


# =============================================================================
#  PREPROCESAMIENTO
# =============================================================================
def generar_header_custom_pattern(n_elec=16):
    labels = []
    for i in range(1, n_elec + 1):
        el_in = i; el_out = (i % n_elec) + 1; el_ref = (el_out % n_elec) + 1
        for m in range(1, n_elec + 1):
            if m not in (el_in, el_out, el_ref):
                labels.append(f"Inj_{el_in}_{el_out}_Ref_{el_ref}_Meas_{m}")
    return labels

def construir_grupos(volt_cols):
    grupos_par = defaultdict(list); grupos_elec = defaultdict(list)
    for idx, col in enumerate(volt_cols):
        p = col.split('_')
        grupos_par[f'{p[1]}_{p[2]}'].append(idx)
        grupos_elec[int(p[6])].append(idx)
    pares_ord = sorted(grupos_par, key=lambda x: (int(x.split('_')[0]), int(x.split('_')[1])))
    return grupos_par, grupos_elec, pares_ord, sorted(grupos_elec)

def calcular_momentos(V, grupos_dict, claves):
    N, ng = V.shape[0], len(claves); out = np.zeros((N, ng * 4))
    for g, k in enumerate(claves):
        grp = V[:, grupos_dict[k]]; b = g * 4
        out[:, b] = np.mean(grp, axis=1); out[:, b+1] = np.var(grp, axis=1)
        out[:, b+2] = stats.skew(grp, axis=1); out[:, b+3] = stats.kurtosis(grp, axis=1)
    return out

def scale_sigma(s):   return (s - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)
def unscale_sigma(s): return s * (SIGMA_MAX - SIGMA_MIN) + SIGMA_MIN


# =============================================================================
#  CARGA POR FORMA
# =============================================================================
def cargar_forma(nombre_forma, nombre_patron):
    """Carga voltajes crudos + sigmas para una forma y patrón específicos."""
    cfg = PATRONES[nombre_patron]
    ini, fin = FORMAS[nombre_forma]
    df = pd.read_csv(cfg['ruta'], sep=';', header=None if not cfg['header'] else 0)
    filas = df.iloc[ini:fin]

    if cfg['tipo'] == 'raw432':
        volt = filas.iloc[:, :N_VOLTAJES_432].values.astype(float)
        sig  = filas.iloc[:, N_VOLTAJES_432:N_VOLTAJES_432+N_SIGMA].values.astype(float)
        cols = None
    else:  # momentos337
        volt = filas.iloc[:, :N_VOLTAJES_208].values.astype(float)
        sig  = filas.iloc[:, N_ENTRADA_208:N_ENTRADA_208+N_SIGMA].values.astype(float)
        cols = list(df.columns[:N_VOLTAJES_208]) if cfg['header'] else generar_header_custom_pattern()
    return volt, sig, cols


def construir_entradas_432(volt):
    v_min, v_max = volt.min(axis=1, keepdims=True), volt.max(axis=1, keepdims=True)
    return (volt - v_min) / (v_max - v_min + 1e-12)

def construir_entradas_337(volt, cols):
    v_min, v_max = volt.min(axis=1, keepdims=True), volt.max(axis=1, keepdims=True)
    v_norm = (volt - v_min) / (v_max - v_min + 1e-12)
    l2 = np.linalg.norm(volt, axis=1)
    g_par, g_elec, par_ord, elec_ord = construir_grupos(cols)
    return np.concatenate([v_norm, l2.reshape(-1, 1),
                           calcular_momentos(volt, g_par, par_ord),
                           calcular_momentos(volt, g_elec, elec_ord)], axis=1)

def construir_entradas(nombre_patron, volt, cols):
    if PATRONES[nombre_patron]['tipo'] == 'raw432':
        return construir_entradas_432(volt)
    return construir_entradas_337(volt, cols)


# =============================================================================
#  SPLITS (estratificado por geometría: 500 grupos)
# =============================================================================
def preparar_split_geometria(entradas, sigmas, seed):
    """Stratified split: 500 geometrías × 40 conductividades cada una."""
    N = len(entradas)
    n_geo = 500
    muestras_x_geo = N // n_geo
    labels = np.repeat(np.arange(n_geo), muestras_x_geo)
    if len(labels) != N:
        labels = labels[:N]
    idx = np.arange(N)
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    idx_trainval, idx_test = next(sss_test.split(idx, labels))
    val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    labels_tv = labels[idx_trainval]
    idx_tr, idx_vl = next(sss_val.split(idx_trainval, labels_tv))
    idx_train = idx_trainval[idx_tr]; idx_val = idx_trainval[idx_vl]
    sig_sc = scale_sigma(sigmas)
    return (entradas[idx_train], entradas[idx_val], entradas[idx_test],
            sig_sc[idx_train], sig_sc[idx_val], sigmas[idx_test])


# =============================================================================
#  ESCALADO DE MOMENTOS
# =============================================================================
def escalar_momentos(X_train, X_val, X_test, col_ini):
    scaler = StandardScaler()
    Xtr = X_train.copy(); Xvl = X_val.copy(); Xte = X_test.copy()
    Xtr[:, col_ini:] = scaler.fit_transform(X_train[:, col_ini:])
    Xvl[:, col_ini:] = scaler.transform(X_val[:, col_ini:])
    Xte[:, col_ini:] = scaler.transform(X_test[:, col_ini:])
    return Xtr, Xvl, Xte


# =============================================================================
#  ARQUITECTURA (M1)
# =============================================================================
class M1(nn.Module):
    def __init__(self, input_dim, output_dim=N_SIGMA):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 1024),      nn.ReLU(),
            nn.Linear(1024, 1024),     nn.ReLU(),
            nn.Linear(1024, output_dim), nn.ReLU(),
        )
    def forward(self, x): return self.red(x)


# =============================================================================
#  ENTRENAMIENTO
# =============================================================================
def make_loader(X, Y, shuffle):
    ds = TensorDataset(torch.tensor(X).float(), torch.tensor(Y).float())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

def entrenar(modelo, train_loader, val_loader, optimizador, scheduler, criterio):
    hist_train, hist_val, hist_lr = [], [], []
    for epoca in range(1, NUM_EPOCAS + 1):
        modelo.train(); tot_t = 0.0
        for X_b, Y_b in train_loader:
            optimizador.zero_grad()
            loss = criterio(modelo(X_b), Y_b)
            loss.backward(); optimizador.step(); tot_t += loss.item()
        modelo.eval(); tot_v = 0.0
        with torch.no_grad():
            for X_b, Y_b in val_loader:
                tot_v += criterio(modelo(X_b), Y_b).item()
        lt = tot_t / len(train_loader); lv = tot_v / len(val_loader)
        scheduler.step(lv)
        hist_train.append(lt); hist_val.append(lv); hist_lr.append(optimizador.param_groups[0]['lr'])
        if epoca % 25 == 0 or epoca == 1:
            print(f"  Época {epoca:>4d}/{NUM_EPOCAS}  train={lt:.6f}  val={lv:.6f}  lr={hist_lr[-1]:.2e}")
    return hist_train, hist_val, hist_lr


# =============================================================================
#  MÉTRICAS
# =============================================================================
def binarizar(sigmas, umbral=UMBRAL_OBJETO):
    return (sigmas >= umbral).astype(int)

def calcular_metricas(gt_array, pred_array):
    mse = mean_squared_error(gt_array, pred_array)
    rmse = np.sqrt(mse); mae = mean_absolute_error(gt_array, pred_array)
    r2 = r2_score(gt_array, pred_array)
    mape_m = np.zeros(len(gt_array))
    for i in range(len(gt_array)):
        mask = gt_array[i] >= UMBRAL_OBJETO
        if mask.sum() == 0:
            mape_m[i] = np.nan; continue
        mape_m[i] = np.mean(np.abs(pred_array[i, mask] - gt_array[i, mask]) / gt_array[i, mask]) * 100.0
    bin_gt = binarizar(gt_array).ravel(); bin_pred = binarizar(pred_array).ravel()
    return {'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2),
            'mape_media': float(np.nanmean(mape_m)), 'mape_std': float(np.nanstd(mape_m)),
            'accuracy': float(accuracy_score(bin_gt, bin_pred) * 100.0),
            'kappa': float(cohen_kappa_score(bin_gt, bin_pred)),
            'n_muestras': int(len(gt_array))}

def predecir(modelo, X):
    modelo.eval()
    with torch.no_grad():
        return np.clip(unscale_sigma(modelo(torch.tensor(X).float()).numpy()), SIGMA_MIN, SIGMA_MAX)


# =============================================================================
#  EXPERIMENTO
# =============================================================================
def correr_experimento(nombre_forma, nombre_patron, semilla, dir_salida):
    nombre_exp = f"{nombre_forma}_{nombre_patron}_seed{semilla}"
    ruta_json = os.path.join(dir_salida, f"experimento_{nombre_exp}.json")
    if os.path.exists(ruta_json):
        with open(ruta_json) as f:
            met = json.load(f)['metricas_test']
        print(f"  YA EXISTE: {nombre_exp} (MAPE={met['mape_media']:.2f}%)")
        return met

    print(f"\n{'='*60}")
    print(f"{nombre_exp}")
    print(f"{'='*60}")
    t0 = time.time()

    # Cargar
    print(f"  Cargando {nombre_forma} / {nombre_patron}...")
    volt, sig, cols = cargar_forma(nombre_forma, nombre_patron)
    ent = construir_entradas(nombre_patron, volt, cols)
    print(f"    {len(sig)} muestras, {ent.shape[1]} features")

    # Split
    X_train, X_val, X_test, Y_train, Y_val, gt_test = preparar_split_geometria(ent, sig, semilla)
    print(f"  Split → train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # Escalar momentos si custom
    if PATRONES[nombre_patron]['tipo'] == 'momentos337':
        X_train, X_val, X_test = escalar_momentos(X_train, X_val, X_test, col_ini=N_VOLTAJES_208 + 1)

    # Entrenar
    train_loader = make_loader(X_train, Y_train, shuffle=True)
    val_loader   = make_loader(X_val,   Y_val,   shuffle=False)
    torch.manual_seed(semilla); np.random.seed(semilla)
    modelo = M1(input_dim=X_train.shape[1])
    criterio = nn.MSELoss()
    optimizador = optim.AdamW(modelo.parameters(), lr=LR_INICIAL, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizador, 'min', factor=FACTOR_SCH, patience=PATIENCE_SCH, min_lr=MIN_LR)
    hist_train, hist_val, hist_lr = entrenar(modelo, train_loader, val_loader, optimizador, scheduler, criterio)

    # Evaluar
    pred_test = predecir(modelo, X_test)
    metricas = calcular_metricas(gt_test, pred_test)
    print(f"  Test → MAPE={metricas['mape_media']:.2f}%  RMSE={metricas['rmse']:.4f}  "
          f"MAE={metricas['mae']:.4f}  R²={metricas['r2']:.4f}  Acc={metricas['accuracy']:.2f}%  "
          f"Kappa={metricas['kappa']:.3f}")
    print(f"  Tiempo: {(time.time()-t0)/60:.1f} min")

    # Guardar
    os.makedirs(dir_salida, exist_ok=True)
    torch.save(modelo.state_dict(), os.path.join(dir_salida, f"modelo_{nombre_exp}.pth"))
    resultado = {
        'experimento': nombre_exp, 'forma': nombre_forma, 'patron': nombre_patron,
        'semilla': semilla, 'n_train': len(X_train), 'n_val': len(X_val), 'n_test': len(X_test),
        'input_dim': X_train.shape[1], 'num_epocas': NUM_EPOCAS,
        'mejor_val_mse': float(min(hist_val)), 'epoca_mejor_val': int(np.argmin(hist_val) + 1),
        'tiempo_train_min': round((time.time()-t0)/60, 2),
        'metricas_test': metricas,
    }
    with open(ruta_json, 'w') as f:
        json.dump(resultado, f, indent=2)
    print(f"  Guardado: {ruta_json}")
    return metricas


# =============================================================================
#  MAIN
# =============================================================================
if __name__ == '__main__':
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    t0 = time.time()

    print("=" * 60)
    print("EIT V5 — ENTRENAMIENTO POR FORMA INDIVIDUAL")
    print("=" * 60)
    print(f"Formas  : {list(FORMAS.keys())}")
    print(f"Patrones: {list(PATRONES.keys())}")
    print(f"Semillas: {SEMILLAS}")
    total = len(FORMAS) * len(PATRONES) * len(SEMILLAS)
    print(f"Total   : {total} experimentos")
    print(f"Salida  : {DIR_RESULTADOS}/")
    print(f"Inicio  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    metricas = defaultdict(lambda: defaultdict(dict))
    for nombre_forma in FORMAS:
        for nombre_patron in PATRONES:
            for semilla in SEMILLAS:
                met = correr_experimento(nombre_forma, nombre_patron, semilla, DIR_RESULTADOS)
                metricas[nombre_forma][nombre_patron][semilla] = met

    # ── Tabla resumen ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("RESUMEN — media±std por forma y patrón")
    print(f"{'='*60}")

    filas = []
    for forma in FORMAS:
        for patron in PATRONES:
            vals = list(metricas[forma][patron].values())
            if not vals:
                continue
            mapes = [v['mape_media'] for v in vals]
            rmses = [v['rmse'] for v in vals]
            maes  = [v['mae'] for v in vals]
            r2s   = [v['r2'] for v in vals]
            accs  = [v['accuracy'] for v in vals]
            kappas = [v['kappa'] for v in vals]
            filas.append({
                'Forma': forma, 'Patrón': patron,
                'MAPE_%': f"{np.mean(mapes):.2f}±{np.std(mapes):.2f}",
                'RMSE': f"{np.mean(rmses):.4f}±{np.std(rmses):.4f}",
                'MAE':  f"{np.mean(maes):.4f}±{np.std(maes):.4f}",
                'R²':   f"{np.mean(r2s):.4f}±{np.std(r2s):.4f}",
                'Acc_%': f"{np.mean(accs):.2f}±{np.std(accs):.2f}",
                'κ':    f"{np.mean(kappas):.3f}±{np.std(kappas):.3f}",
            })
            print(f"  {forma:>14} {patron:>9}: MAPE={np.mean(mapes):.2f}%  "
                  f"RMSE={np.mean(rmses):.4f}  Acc={np.mean(accs):.2f}%  κ={np.mean(kappas):.3f}")

    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(DIR_RESULTADOS, 'resumen_metricas.csv'), index=False)

    # ── Comparación adj_mono vs custom por forma ─────────────────────────
    print(f"\n{'='*60}")
    print("COMPARACIÓN: Adjacent+Mono vs Custom por forma")
    print(f"{'='*60}")
    for forma in FORMAS:
        a = list(metricas[forma].get('adj_mono', {}).values())
        c = list(metricas[forma].get('custom', {}).values())
        if not a or not c:
            continue
        mape_a = np.mean([v['mape_media'] for v in a])
        mape_c = np.mean([v['mape_media'] for v in c])
        dif = mape_c - mape_a
        ganador = "Custom" if dif < 0 else "Adj+Mon"
        print(f"  {forma:>14}: Adj+Mon={mape_a:.2f}%  Custom={mape_c:.2f}%  (dif={dif:+.2f}pp → {ganador})")

    # ── Exportar LaTeX ───────────────────────────────────────────────────
    ruta_latex = os.path.join(DIR_RESULTADOS, 'tabla_resumen.tex')
    with open(ruta_latex, 'w') as f:
        f.write('\\begin{table}[h]\n\\centering\n')
        f.write('\\caption{Resultados por forma y patr\\\'on de voltaje. '
                'Arquitectura M1. Media $\\pm$ std sobre 2 semillas.}\n')
        f.write('\\label{tab:formas}\n')
        f.write('\\begin{tabular}{lcccccc}\n\\hline\n')
        f.write('Forma & Patr\\\'on & MAPE (\\%) & RMSE & MAE & Acc (\\%) & $\\kappa$ \\\\\n\\hline\n')
        for row in filas:
            f.write(f"{row['Forma']} & {row['Patrón']} & {row['MAPE_%']} & "
                    f"{row['RMSE']} & {row['MAE']} & {row['Acc_%']} & {row['κ']} \\\\\n")
        f.write('\\hline\n\\end{tabular}\n\\end{table}\n')
    print(f"\n  LaTeX: {ruta_latex}")

    print(f"\n{'='*60}")
    print(f"V5 COMPLETADO: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Tiempo total: {(time.time()-t0)/60:.1f} min")
    print(f"Resultados: {DIR_RESULTADOS}/")
    print(f"{'='*60}")
