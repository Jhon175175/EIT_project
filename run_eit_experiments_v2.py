#!/usr/bin/env python3
"""
run_eit_experiments_v2.py
=========================
Protocolo de experimentos EIT Reconstruction V4.1 — 7 datasets, 3 semillas.

CAMBIO PRINCIPAL vs V1:
  - Dataset 'all_of_them' usa split ESTRATIFICADO por forma (StratifiedShuffleSplit)
    garantizando que train/val/test tengan exactamente la misma proporción de cada
    una de las 6 formas base. Los demás datasets usan split aleatorio simple.

Uso:
  python run_eit_experiments_v2.py

Salidas en ./resultados_experimentos/:
  experimento_<dataset>_seed<semilla>.json
  modelo_<dataset>_seed<semilla>.pth
  curvas_<dataset>_seed<semilla>.png
  tabla_mape_cruzada.csv / .tex
  resumen_metricas.csv
  tabla_resumen.tex
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.io as sio
import scipy.stats as stats
from collections import defaultdict
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# =============================================================================
#  CONFIGURACIÓN GLOBAL
# =============================================================================

DIR_DATOS      = '.'
DIR_RESULTADOS = './resultados_experimentos'


#   'v41_1obj_near_boundary_208V.csv'      → una sola forma
#   'v41_1obj_star_208V.csv'               → una sola forma
#   'v41_1obj_concave_208V.csv'            → una sola forma
#   'v41_1obj_filiforme_208V.csv'          → una sola forma
#   'v41_objs_dominant_208V'           → una sola forma
#   'v41_objs_close_pair_208V.csv'         → una sola forma
#   'v41_todas_las_formas_208V_500_20.csv'        → dataset COMBINADO (6 formas)

# Datasets: clave → nombre CSV
DATASETS = {
    # 'concave'       : 'v41_1obj_concave_208V.csv',
    # 'filiforme'     : 'v41_1obj_filiforme_208V.csv',
    # 'near_boundary' : 'v41_1obj_near_boundary_208V.csv',
    # 'star'          : 'v41_1obj_star_208V.csv',
    # 'close_pair'    : 'v41_objs_close_pair_208V.csv',
    # 'dominant'      : 'v41_objs_dominant_208V.csv',
    'all_of_them'   : 'v41_objs_todos_208V_500_40.csv'
}

# Datasets que requieren split estratificado por forma
# Clave → número de formas base y muestras por forma esperadas
DATASETS_COMBINADOS = {
    'all_of_them': {
        'n_formas'       : 6,
        'muestras_x_forma': 20000,   # ajustar si se usa versión 120k (20000)
    }
}

SEMILLAS = [30, 150, 600]

# Hiperparámetros
BATCH_SIZE   = 32
NUM_EPOCAS   = 250
LR_INICIAL   = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE_SCH = 10
FACTOR_SCH   = 0.1
MIN_LR       = 1e-6

# Dimensiones fijas V4.1
N_VOLTAJES    = 208
N_ENTRADA     = 209       # 208 volt + 1 NormaL2
N_SIGMA       = 844
SIGMA_MIN     = 1.0
SIGMA_MAX     = 100.0
UMBRAL_OBJETO = 40.0

TEST_SIZE = 0.15
VAL_SIZE  = 0.15


# =============================================================================
#  PREPROCESAMIENTO
# =============================================================================

def cargar_csv(ruta_csv):
    """Carga el CSV y devuelve voltajes crudos, normaL2, sigmas y nombres de col."""
    df          = pd.read_csv(ruta_csv, sep=';', header=0)
    volt_crudos = df.iloc[:, :N_VOLTAJES].values.astype(float)
    norma_l2    = df.iloc[:, N_VOLTAJES].values.astype(float)
    sigmas      = df.iloc[:, N_ENTRADA:N_ENTRADA + N_SIGMA].values.astype(float)
    volt_cols   = list(df.columns[:N_VOLTAJES])
    return volt_crudos, norma_l2, sigmas, volt_cols


def construir_grupos(volt_cols):
    grupos_par  = defaultdict(list)
    grupos_elec = defaultdict(list)
    for idx, col in enumerate(volt_cols):
        partes = col.split('_')
        el_in  = int(partes[1])
        el_out = int(partes[2])
        meas   = int(partes[6])
        grupos_par[f'{el_in}_{el_out}'].append(idx)
        grupos_elec[meas].append(idx)
    pares_ord = sorted(grupos_par.keys(),
                       key=lambda x: (int(x.split('_')[0]), int(x.split('_')[1])))
    elecs_ord = sorted(grupos_elec.keys())
    return grupos_par, grupos_elec, pares_ord, elecs_ord


def calcular_momentos(volt_matrix, grupos_dict, claves_ordenadas):
    """4 momentos (media, varianza, skewness, curtosis) por grupo."""
    N        = volt_matrix.shape[0]
    n_grupos = len(claves_ordenadas)
    out      = np.zeros((N, n_grupos * 4))
    for g, clave in enumerate(claves_ordenadas):
        idx_cols    = grupos_dict[clave]
        grupo       = volt_matrix[:, idx_cols]
        b           = g * 4
        out[:, b+0] = np.mean(grupo,        axis=1)
        out[:, b+1] = np.var(grupo,         axis=1)
        out[:, b+2] = stats.skew(grupo,     axis=1)
        out[:, b+3] = stats.kurtosis(grupo, axis=1)
    return out


def construir_entradas(volt_crudos, norma_l2, volt_cols):
    """337 features: 208 volt_norm + 1 NormaL2 + 64 mom_par + 64 mom_elec."""
    volt_min  = volt_crudos.min(axis=1, keepdims=True)
    volt_max  = volt_crudos.max(axis=1, keepdims=True)
    volt_norm = (volt_crudos - volt_min) / (volt_max - volt_min + 1e-12)

    grupos_par, grupos_elec, pares_ord, elecs_ord = construir_grupos(volt_cols)
    mom_par  = calcular_momentos(volt_crudos, grupos_par,  pares_ord)
    mom_elec = calcular_momentos(volt_crudos, grupos_elec, elecs_ord)

    return np.concatenate([
        volt_norm,
        norma_l2.reshape(-1, 1),
        mom_par,
        mom_elec
    ], axis=1)


def scale_sigma(s):
    return (s - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)


def unscale_sigma(s_sc):
    return s_sc * (SIGMA_MAX - SIGMA_MIN) + SIGMA_MIN


# =============================================================================
#  SPLITS — simple y estratificado
# =============================================================================

def construir_etiquetas_forma(n_total, n_formas, muestras_x_forma):
    """
    Construye vector de etiquetas de clase (forma) asumiendo que el CSV
    tiene las formas apiladas verticalmente en bloques de muestras_x_forma.

    Ejemplo: 60000 muestras, 6 formas, 10000 por forma →
             labels = [0,0,...,0, 1,1,...,1, ..., 5,5,...,5]
    """
    labels = np.repeat(np.arange(n_formas), muestras_x_forma)
    # Si el total no coincide exactamente, recortar o advertir
    if len(labels) != n_total:
        print(f"  AVISO: etiquetas generadas ({len(labels)}) != muestras en CSV ({n_total})")
        labels = labels[:n_total]
    return labels


def preparar_splits_simple(entradas, sigmas, seed):
    """Split aleatorio simple — para datasets de una sola forma."""
    idx = np.arange(len(entradas))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, random_state=seed
    )
    val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_ratio, random_state=seed
    )
    X_train = entradas[idx_train];  Y_train = scale_sigma(sigmas[idx_train])
    X_val   = entradas[idx_val];    Y_val   = scale_sigma(sigmas[idx_val])
    X_test  = entradas[idx_test];   Y_test  = sigmas[idx_test]
    return X_train, X_val, X_test, Y_train, Y_val, Y_test, idx_test


def preparar_splits_estratificado(entradas, sigmas, seed, n_formas, muestras_x_forma):
    """
    Split estratificado por forma — para dataset combinado all_of_them.

    Garantiza que train/val/test tengan exactamente la misma proporción
    de cada una de las n_formas clases, independientemente del orden en
    que las muestras aparecen en el CSV.

    Pasos:
      1. Genera etiquetas de clase basadas en la estructura vertical del CSV
      2. StratifiedShuffleSplit → separa test con distribución uniforme
      3. StratifiedShuffleSplit sobre trainval → separa val con distribución uniforme
    """
    labels = construir_etiquetas_forma(len(entradas), n_formas, muestras_x_forma)
    idx    = np.arange(len(entradas))

    # ── Separar test ──────────────────────────────────────────────────────
    sss_test = StratifiedShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=seed
    )
    idx_trainval, idx_test = next(sss_test.split(idx, labels))

    # ── Separar val del trainval ──────────────────────────────────────────
    val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
    sss_val   = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=seed
    )
    labels_trainval = labels[idx_trainval]
    idx_rel_train, idx_rel_val = next(sss_val.split(idx_trainval, labels_trainval))
    idx_train = idx_trainval[idx_rel_train]
    idx_val   = idx_trainval[idx_rel_val]

    # ── Verificar distribución ────────────────────────────────────────────
    print(f"  Verificación estratificación ({n_formas} formas):")
    for split_name, split_idx in [('train', idx_train), ('val', idx_val), ('test', idx_test)]:
        counts = np.bincount(labels[split_idx], minlength=n_formas)
        print(f"    {split_name:5s} ({len(split_idx):6d}): {counts.tolist()}")

    X_train = entradas[idx_train];  Y_train = scale_sigma(sigmas[idx_train])
    X_val   = entradas[idx_val];    Y_val   = scale_sigma(sigmas[idx_val])
    X_test  = entradas[idx_test];   Y_test  = sigmas[idx_test]
    return X_train, X_val, X_test, Y_train, Y_val, Y_test, idx_test


def preparar_splits(nombre_ds, entradas, sigmas, seed):
    """
    Despachador: usa estratificado para datasets combinados, simple para el resto.
    """
    if nombre_ds in DATASETS_COMBINADOS:
        cfg = DATASETS_COMBINADOS[nombre_ds]
        print(f"  Usando split ESTRATIFICADO por forma ({cfg['n_formas']} formas)")
        return preparar_splits_estratificado(
            entradas, sigmas, seed,
            n_formas=cfg['n_formas'],
            muestras_x_forma=cfg['muestras_x_forma']
        )
    else:
        return preparar_splits_simple(entradas, sigmas, seed)


def escalar_momentos(X_train, X_val, X_test):
    """StandardScaler sobre columnas de momentos (cols 209+), fit solo sobre train."""
    col_ini    = N_VOLTAJES + 1
    scaler     = StandardScaler()
    X_train_sc = X_train.copy()
    X_val_sc   = X_val.copy()
    X_test_sc  = X_test.copy()
    X_train_sc[:, col_ini:] = scaler.fit_transform(X_train[:, col_ini:])
    X_val_sc[:,   col_ini:] = scaler.transform(X_val[:,   col_ini:])
    X_test_sc[:,  col_ini:] = scaler.transform(X_test[:,  col_ini:])
    return X_train_sc, X_val_sc, X_test_sc, scaler


def make_loader(X, Y, shuffle):
    ds = TensorDataset(torch.tensor(X).float(), torch.tensor(Y).float())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


# =============================================================================
#  ARQUITECTURA
# =============================================================================

class redEIT(nn.Module):
    """Red densa EIT. input_dim=337 con momentos."""
    def __init__(self, input_dim, output_dim=N_SIGMA):
        super(redEIT, self).__init__()
        self.red = nn.Sequential(
            nn.Linear(input_dim, 512),  nn.ReLU(),
            nn.Linear(512, 1024),       nn.ReLU(),
            nn.Linear(1024, 1024),      nn.ReLU(),
            nn.Linear(1024, output_dim), nn.ReLU()
        )

    def forward(self, x):
        return self.red(x)


# =============================================================================
#  ENTRENAMIENTO
# =============================================================================

def entrenar(modelo, train_loader, val_loader, optimizador, scheduler, criterio):
    hist_train, hist_val, hist_lr = [], [], []

    for epoca in range(1, NUM_EPOCAS + 1):
        modelo.train()
        tot_train = 0.0
        for X_b, Y_b in train_loader:
            optimizador.zero_grad()
            pred = modelo(X_b)
            loss = criterio(pred, Y_b)
            loss.backward()
            optimizador.step()
            tot_train += loss.item()

        modelo.eval()
        tot_val = 0.0
        with torch.no_grad():
            for X_v, Y_v in val_loader:
                tot_val += criterio(modelo(X_v), Y_v).item()

        loss_t = tot_train / len(train_loader)
        loss_v = tot_val   / len(val_loader)
        scheduler.step(loss_v)
        lr_actual = optimizador.param_groups[0]['lr']

        hist_train.append(loss_t)
        hist_val.append(loss_v)
        hist_lr.append(lr_actual)

        if epoca % 25 == 0 or epoca == 1:
            print(f"  Época {epoca:>4d}/{NUM_EPOCAS}  "
                  f"train={loss_t:.6f}  val={loss_v:.6f}  lr={lr_actual:.2e}")

    return hist_train, hist_val, hist_lr


# =============================================================================
#  MÉTRICAS
# =============================================================================

def calcular_metricas(gt_array, pred_array):
    """Métricas sobre escala física [1, 100] S/m."""
    mse  = mean_squared_error(gt_array, pred_array)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(gt_array, pred_array)
    r2   = r2_score(gt_array, pred_array)

    mape_por_muestra = np.zeros(len(gt_array))
    for i in range(len(gt_array)):
        mask = gt_array[i] >= UMBRAL_OBJETO
        if mask.sum() == 0:
            mape_por_muestra[i] = np.nan
            continue
        gt_obj   = gt_array[i, mask]
        pred_obj = pred_array[i, mask]
        mape_por_muestra[i] = np.mean(np.abs(pred_obj - gt_obj) / gt_obj) * 100.0

    return {
        'mse'          : float(mse),
        'rmse'         : float(rmse),
        'mae'          : float(mae),
        'r2'           : float(r2),
        'mape_media'   : float(np.nanmean(mape_por_muestra)),
        'mape_std'     : float(np.nanstd(mape_por_muestra)),
        'mape_mediana' : float(np.nanmedian(mape_por_muestra)),
        'n_muestras'   : int(len(gt_array)),
    }


def predecir(modelo, X_sc):
    """Predicciones en escala física [1, 100]."""
    modelo.eval()
    with torch.no_grad():
        pred_sc = modelo(torch.tensor(X_sc).float()).numpy()
    return unscale_sigma(pred_sc)


# =============================================================================
#  CURVAS
# =============================================================================

def guardar_curvas(hist_train, hist_val, hist_lr, ruta):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(hist_train, label='Train MSE', color='steelblue', lw=1.5)
    axes[0].plot(hist_val,   label='Val MSE',   color='coral',     lw=1.5)
    axes[0].set_xlabel('Época'); axes[0].set_ylabel('MSE (normalizado)')
    axes[0].set_title('Curvas de aprendizaje'); axes[0].legend(); axes[0].grid(True, alpha=0.4)

    axes[1].plot(hist_lr, color='seagreen', lw=1.5)
    axes[1].set_xlabel('Época'); axes[1].set_ylabel('Learning Rate')
    axes[1].set_title('Evolución del LR'); axes[1].set_yscale('log'); axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


# =============================================================================
#  EXPERIMENTO INDIVIDUAL
# =============================================================================

def correr_experimento(nombre_ds, ruta_csv, semilla, dir_resultados):
    nombre_exp = f"{nombre_ds}_seed{semilla}"
    print(f"\n{'='*65}")
    print(f"EXPERIMENTO: {nombre_exp}")
    print(f"{'='*65}")
    t0 = time.time()

    # ── Cargar y preprocesar ───────────────────────────────────────────────
    volt_crudos, norma_l2, sigmas, volt_cols = cargar_csv(ruta_csv)
    entradas = construir_entradas(volt_crudos, norma_l2, volt_cols)
    print(f"Dataset cargado: {len(sigmas)} muestras  |  {entradas.shape[1]} features")

    X_train, X_val, X_test, Y_train, Y_val, gt_test, idx_test = preparar_splits(
        nombre_ds, entradas, sigmas, semilla
    )
    X_train_sc, X_val_sc, X_test_sc, scaler_mom = escalar_momentos(X_train, X_val, X_test)

    train_loader = make_loader(X_train_sc, Y_train, shuffle=True)
    val_loader   = make_loader(X_val_sc,   Y_val,   shuffle=False)
    print(f"Split → train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # ── Modelo ────────────────────────────────────────────────────────────
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    INPUT_DIM   = X_train_sc.shape[1]
    modelo      = redEIT(input_dim=INPUT_DIM)
    criterio    = nn.MSELoss()
    optimizador = optim.AdamW(modelo.parameters(), lr=LR_INICIAL, weight_decay=WEIGHT_DECAY)
    scheduler   = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode='min', factor=FACTOR_SCH, patience=PATIENCE_SCH, min_lr=MIN_LR
    )

    # ── Entrenar ──────────────────────────────────────────────────────────
    hist_train, hist_val, hist_lr = entrenar(
        modelo, train_loader, val_loader, optimizador, scheduler, criterio
    )
    t_train = time.time() - t0
    print(f"Entrenamiento: {t_train/60:.1f} min  |  "
          f"mejor val MSE={min(hist_val):.6f} (época {np.argmin(hist_val)+1})")

    # ── Evaluar ───────────────────────────────────────────────────────────
    pred_test = predecir(modelo, X_test_sc)
    metricas  = calcular_metricas(gt_test, pred_test)
    print(f"Test  →  MAPE={metricas['mape_media']:.2f}%  "
          f"R²={metricas['r2']:.4f}  RMSE={metricas['rmse']:.4f}")

    # ── Guardar ───────────────────────────────────────────────────────────
    os.makedirs(dir_resultados, exist_ok=True)
    guardar_curvas(hist_train, hist_val, hist_lr,
                   os.path.join(dir_resultados, f"curvas_{nombre_exp}.png"))
    torch.save(modelo.state_dict(),
               os.path.join(dir_resultados, f"modelo_{nombre_exp}.pth"))

    resultado = {
        'experimento'       : nombre_exp,
        'dataset_train'     : nombre_ds,
        'semilla'           : semilla,
        'estratificado'     : nombre_ds in DATASETS_COMBINADOS,
        'n_muestras_total'  : int(len(sigmas)),
        'n_train'           : int(len(X_train)),
        'n_val'             : int(len(X_val)),
        'n_test'            : int(len(X_test)),
        'input_dim'         : int(INPUT_DIM),
        'num_epocas'        : NUM_EPOCAS,
        'lr_inicial'        : LR_INICIAL,
        'mejor_val_mse'     : float(min(hist_val)),
        'epoca_mejor_val'   : int(np.argmin(hist_val) + 1),
        'tiempo_train_min'  : round(t_train / 60, 2),
        'metricas_test_propio': metricas,
        'hist_train'        : hist_train,
        'hist_val'          : hist_val,
        'hist_lr'           : hist_lr,
    }
    ruta_json = os.path.join(dir_resultados, f"experimento_{nombre_exp}.json")
    with open(ruta_json, 'w') as f:
        json.dump(resultado, f, indent=2)
    print(f"Guardado: {ruta_json}")

    return modelo, scaler_mom, metricas, X_test_sc, gt_test, nombre_exp


# =============================================================================
#  EVALUACIÓN CRUZADA
# =============================================================================

def evaluar_cruzado(modelos_info, dir_resultados):
    print(f"\n{'='*65}\nEVALUACIÓN CRUZADA\n{'='*65}")

    nombres_exp = [m['nombre_exp'] for m in modelos_info]
    nombres_ds  = list(modelos_info[0]['datasets_test'].keys())
    tabla_mape  = pd.DataFrame(index=nombres_exp, columns=nombres_ds, dtype=float)

    for info in modelos_info:
        nombre_exp = info['nombre_exp']
        modelo     = info['modelo']
        print(f"\nEvaluando: {nombre_exp}")
        for nombre_ds, (X_test_sc, gt_test) in info['datasets_test'].items():
            pred = predecir(modelo, X_test_sc)
            met  = calcular_metricas(gt_test, pred)
            tabla_mape.loc[nombre_exp, nombre_ds] = round(met['mape_media'], 2)
            print(f"  → {nombre_ds}: MAPE={met['mape_media']:.2f}%")

    return tabla_mape


# =============================================================================
#  RESUMEN Y LATEX
# =============================================================================

def construir_resumen(dir_resultados):
    filas = []
    for nombre_ds in DATASETS.keys():
        mapes, r2s, rmses = [], [], []
        for semilla in SEMILLAS:
            ruta = os.path.join(dir_resultados, f"experimento_{nombre_ds}_seed{semilla}.json")
            if not os.path.exists(ruta):
                continue
            with open(ruta) as f:
                res = json.load(f)
            met = res['metricas_test_propio']
            mapes.append(met['mape_media'])
            r2s.append(met['r2'])
            rmses.append(met['rmse'])
        if mapes:
            filas.append({
                'Dataset'     : nombre_ds,
                'MAPE_media_%': round(np.mean(mapes), 2),
                'MAPE_std_%'  : round(np.std(mapes),  2),
                'R2_media'    : round(np.mean(r2s),   4),
                'R2_std'      : round(np.std(r2s),    4),
                'RMSE_media'  : round(np.mean(rmses), 4),
                'RMSE_std'    : round(np.std(rmses),  4),
                'N_semillas'  : len(mapes),
            })
    return pd.DataFrame(filas)


def exportar_latex(tabla_mape, df_resumen, dir_resultados):
    # Tabla cruzada
    ruta = os.path.join(dir_resultados, 'tabla_mape_cruzada.tex')
    with open(ruta, 'w') as f:
        n_cols  = len(tabla_mape.columns)
        col_fmt = 'l' + 'c' * n_cols
        f.write('\\begin{table}[h]\n\\centering\n')
        f.write('\\caption{Cross-evaluation MAPE (\\%) by training dataset and test set. Lower is better.}\n')
        f.write('\\label{tab:mape_cruzado}\n')
        f.write(f'\\begin{{tabular}}{{{col_fmt}}}\n\\hline\n')
        f.write('Train $\\backslash$ Test & ' + ' & '.join(tabla_mape.columns) + ' \\\\\n\\hline\n')
        for idx, row in tabla_mape.iterrows():
            vals = []
            for col in tabla_mape.columns:
                v = row[col]
                vals.append(f'\\textbf{{{v:.2f}}}' if v == tabla_mape[col].min() else f'{v:.2f}')
            f.write(idx + ' & ' + ' & '.join(vals) + ' \\\\\n')
        f.write('\\hline\n\\end{tabular}\n\\end{table}\n')

    # Tabla resumen
    ruta2 = os.path.join(dir_resultados, 'tabla_resumen.tex')
    with open(ruta2, 'w') as f:
        f.write('\\begin{table}[h]\n\\centering\n')
        f.write('\\caption{Summary metrics (mean $\\pm$ std over 3 seeds). MAPE on object elements ($\\sigma \\geq 40$ S/m).}\n')
        f.write('\\label{tab:resumen}\n')
        f.write('\\begin{tabular}{lcccc}\n\\hline\n')
        f.write('Dataset & MAPE (\\%) & R$^2$ & RMSE & N seeds \\\\\n\\hline\n')
        for _, row in df_resumen.iterrows():
            f.write(
                f"{row['Dataset']} & "
                f"${row['MAPE_media_%']:.2f} \\pm {row['MAPE_std_%']:.2f}$ & "
                f"${row['R2_media']:.4f} \\pm {row['R2_std']:.4f}$ & "
                f"${row['RMSE_media']:.4f} \\pm {row['RMSE_std']:.4f}$ & "
                f"{row['N_semillas']} \\\\\n"
            )
        f.write('\\hline\n\\end{tabular}\n\\end{table}\n')

    print(f"LaTeX: {ruta}\nLaTeX: {ruta2}")


# =============================================================================
#  MAIN
# =============================================================================

if __name__ == '__main__':
    os.makedirs(DIR_RESULTADOS, exist_ok=True)

    print("PROTOCOLO DE EXPERIMENTOS EIT V2")
    print(f"Datasets          : {list(DATASETS.keys())}")
    print(f"Datasets combinados (estratificados): {list(DATASETS_COMBINADOS.keys())}")
    print(f"Semillas          : {SEMILLAS}")
    print(f"Total experimentos: {len(DATASETS) * len(SEMILLAS)}")
    print(f"Resultados en     : {DIR_RESULTADOS}")

    # ── Fase 1: precargar test sets para evaluación cruzada ───────────────
    print("\n[FASE 1] Precargando test sets de referencia (semilla fija 42)...")
    datasets_test_global = {}

    for nombre_ds, ruta_csv in DATASETS.items():
        ruta_completa = os.path.join(DIR_DATOS, ruta_csv)
        if not os.path.exists(ruta_completa):
            print(f"  AVISO: {ruta_csv} no encontrado, omitido de evaluación cruzada")
            continue
        volt_crudos, norma_l2, sigmas, volt_cols = cargar_csv(ruta_completa)
        entradas = construir_entradas(volt_crudos, norma_l2, volt_cols)
        # Usar la misma lógica de split (estratificado si aplica) con semilla 42
        _, _, X_test, _, _, gt_test, _ = preparar_splits(nombre_ds, entradas, sigmas, seed=42)
        datasets_test_global[nombre_ds] = (X_test, gt_test)
        print(f"  {nombre_ds}: {len(gt_test)} muestras de test")

    # ── Fase 2: entrenar ──────────────────────────────────────────────────
    print("\n[FASE 2] Entrenando modelos...")
    modelos_info = []

    for nombre_ds, ruta_csv in DATASETS.items():
        ruta_completa = os.path.join(DIR_DATOS, ruta_csv)
        if not os.path.exists(ruta_completa):
            print(f"\nAVISO: {ruta_csv} no encontrado, saltando...")
            continue

        for semilla in SEMILLAS:
            modelo, scaler_mom, metricas, X_test_sc, gt_test, nombre_exp = correr_experimento(
                nombre_ds, ruta_completa, semilla, DIR_RESULTADOS
            )

            # Escalar los test sets externos con el scaler de este modelo
            col_ini = N_VOLTAJES + 1
            datasets_test_escalados = {}
            for nombre_ds_ext, (X_test_ext, gt_test_ext) in datasets_test_global.items():
                X_ext_sc = X_test_ext.copy()
                X_ext_sc[:, col_ini:] = scaler_mom.transform(X_test_ext[:, col_ini:])
                datasets_test_escalados[nombre_ds_ext] = (X_ext_sc, gt_test_ext)

            modelos_info.append({
                'nombre_exp'   : nombre_exp,
                'modelo'       : modelo,
                'scaler_mom'   : scaler_mom,
                'datasets_test': datasets_test_escalados,
            })

    # ── Fase 3: evaluación cruzada ────────────────────────────────────────
    print("\n[FASE 3] Evaluación cruzada...")
    if modelos_info:
        tabla_mape = evaluar_cruzado(modelos_info, DIR_RESULTADOS)
        ruta_csv_cruzada = os.path.join(DIR_RESULTADOS, 'tabla_mape_cruzada.csv')
        tabla_mape.to_csv(ruta_csv_cruzada)
        print(f"\nTabla cruzada:\n{tabla_mape}")

    # ── Fase 4: resumen estadístico ───────────────────────────────────────
    print("\n[FASE 4] Resumen estadístico...")
    df_resumen = construir_resumen(DIR_RESULTADOS)
    if not df_resumen.empty:
        ruta_resumen = os.path.join(DIR_RESULTADOS, 'resumen_metricas.csv')
        df_resumen.to_csv(ruta_resumen, index=False)
        print(df_resumen.to_string(index=False))

        # ── Fase 5: LaTeX ──────────────────────────────────────────────────
        print("\n[FASE 5] Exportando LaTeX...")
        exportar_latex(tabla_mape, df_resumen, DIR_RESULTADOS)

    print(f"\n{'='*65}")
    print("PROTOCOLO COMPLETADO")
    print(f"Resultados en: {DIR_RESULTADOS}/")
    print(f"{'='*65}")
