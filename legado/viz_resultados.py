#!/usr/bin/env python3
"""
viz_resultados.py
=================
Visualización de resultados EIT — 5 gráficos comparando A, B, C, D.

Uso:
  python viz_resultados.py

Salidas en ./resultados_experimentos/visualizaciones/
"""

import os, json, warnings, argparse
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.stats as stats
from collections import defaultdict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, cohen_kappa_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────────────────────────────────────
DIR_FASE1   = 'resultados_experimentos_fase1'
DIR_V4      = 'resultados_experimentos'
DIR_SALIDA  = 'resultados_experimentos/visualizaciones'
DIR_DATOS   = '.'

SEMILLAS = [30, 150]
N_SIGMA  = 844
SIGMA_MIN, SIGMA_MAX = 1.0, 100.0
UMBRAL_OBJETO = 40.0

# Colores
C_AZA  = '#4C72B0'
C_NAR  = '#DD8452'
C_VER  = '#55A868'
C_ROJ  = '#C44E52'
COLORES = {'caso_A': C_AZA, 'caso_B': C_NAR, 'caso_C': C_VER, 'caso_D': C_ROJ}
ETIQ    = {'caso_A': 'A (Adj+Mon, orig)', 'caso_B': 'B (Custom, orig)',
           'caso_C': 'C (Adj+Mon, sint)', 'caso_D': 'D (Custom, sint)'}
CASOS = ['caso_A', 'caso_B', 'caso_C', 'caso_D']

# ─── V5 config ────────────────────────────────────────────────────────────────
DIR_FASE5   = 'resultados_experimentos_fase5'
DIR_SALIDA5 = os.path.join(DIR_FASE5, 'visualizaciones')

FORMAS_V5 = ['filiforme', 'concave', 'star', 'dominant', 'near_boundary']
PATRONES_V5 = ['adj_mono', 'custom']
SEMILLAS_V5 = [30, 150]

FORMA_ETIQ = {
    'filiforme': 'Filiforme', 'concave': 'Cóncava', 'star': 'Estrella',
    'dominant': 'Dominante', 'near_boundary': 'Near-boundary',
}
PATRON_ETIQ_V5 = {'adj_mono': 'Adj+Mono', 'custom': 'Custom'}
COLORES_PATRON = {'adj_mono': '#4C72B0', 'custom': '#DD8452'}
COLORES_FORMA = {
    'filiforme': '#4C72B0', 'concave': '#DD8452', 'star': '#55A868',
    'dominant': '#C44E52', 'near_boundary': '#937860',
}

N_VOLTAJES_208 = 208
N_ENTRADA_208  = 209
N_VOLTAJES_432 = 432

# ──────────────────────────────────────────────────────────────────────────────
#  FUNCIONES DE DATOS (adaptadas de v4)
# ──────────────────────────────────────────────────────────────────────────────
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

def cargar_y_preparar(nombre_caso):
    """Carga dataset, construye features, retorna entradas + sigmas físicas."""
    cfg = {
        'caso_A': {'ruta': 'comparison/original_DB/d4.csv', 'tipo': 'raw432'},
        'caso_B': {'ruta': 'comparison/original_DB/original_con_patron_propio.csv', 'tipo': 'momentos337'},
        'caso_C': {'ruta': 'comparison/new_DBs/v41_objs_todos_432V_adj_mono.csv', 'tipo': 'raw432'},
        'caso_D': {'ruta': 'comparison/new_DBs/v41_objs_todos_208V_500_40.csv', 'tipo': 'momentos337'},
    }[nombre_caso]
    ruta = os.path.join(DIR_DATOS, cfg['ruta'])
    if cfg['tipo'] == 'raw432':
        df = pd.read_csv(ruta, sep=';', header=None)
        volt = df.iloc[:, :N_VOLTAJES_432].values.astype(float)
        sig  = df.iloc[:, N_VOLTAJES_432:N_VOLTAJES_432 + N_SIGMA].values.astype(float)
        ent = construir_entradas_432(volt)
        cols = None
    else:
        if nombre_caso == 'caso_B':
            df = pd.read_csv(ruta, sep=';', header=None)
            volt = df.iloc[:, :N_VOLTAJES_208].values.astype(float)
            sig  = df.iloc[:, N_VOLTAJES_208:N_VOLTAJES_208 + N_SIGMA].values.astype(float)
            cols = generar_header_custom_pattern()
        else:
            df = pd.read_csv(ruta, sep=';', header=0)
            volt = df.iloc[:, :N_VOLTAJES_208].values.astype(float)
            sig  = df.iloc[:, N_ENTRADA_208:N_ENTRADA_208 + N_SIGMA].values.astype(float)
            cols = list(df.columns[:N_VOLTAJES_208])
        ent = construir_entradas_337(volt, cols)
    return ent, sig

def obtener_test_set(nombre_caso, semilla=30):
    """Retorna X_test_features + sigma_físicas para un caso y semilla."""
    ent, sig = cargar_y_preparar(nombre_caso)
    if nombre_caso in ('caso_A', 'caso_B'):
        Xt, Yt = ent[8687:], sig[8687:]  # split fijo paper
    else:
        from sklearn.model_selection import StratifiedShuffleSplit
        labels = np.repeat(np.arange(6), 20000)[:120000]
        idx = np.arange(len(ent))
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=semilla)
        _, idx_test = next(sss.split(idx, labels))
        Xt, Yt = ent[idx_test], sig[idx_test]
    return Xt, Yt

def cargar_modelo(nombre_caso, nombre_arch, semilla, input_dim, dir_modelo):
    import torch
    import torch.nn as nn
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

    ruta = os.path.join(dir_modelo, f"modelo_{nombre_caso}_{nombre_arch}_seed{semilla}.pth")
    modelo = M1(input_dim=input_dim)
    modelo.load_state_dict(torch.load(ruta, map_location='cpu'))
    modelo.eval()
    return modelo

def predecir(modelo, X):
    import torch
    with torch.no_grad():
        pred = modelo(torch.tensor(X).float())
        pred = pred.numpy() * (SIGMA_MAX - SIGMA_MIN) + SIGMA_MIN
    return np.clip(pred, SIGMA_MIN, SIGMA_MAX)

def escalar_si_momentos(nombre_caso, X_train, X_test):
    """Reconstruye scaler desde train y aplica a test (solo momentos337)."""
    if nombre_caso in ('caso_A', 'caso_C'):
        return X_test
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_train[:, N_VOLTAJES_208 + 1:])
    Xt = X_test.copy()
    Xt[:, N_VOLTAJES_208 + 1:] = scaler.transform(X_test[:, N_VOLTAJES_208 + 1:])
    return Xt


# ──────────────────────────────────────────────────────────────────────────────
#  CARGA DE RESULTADOS
# ──────────────────────────────────────────────────────────────────────────────

def cargar_resultados():
    """Carga métricas y genera predicciones para los 4 casos."""
    # Leer M_opt
    with open(os.path.join(DIR_FASE1, 'arquitectura_seleccionada.json')) as f:
        m_opt = json.load(f)['m_opt']
    print(f"M_opt = {m_opt}")

    resultados = {}
    for caso in CASOS:
        print(f"\nProcesando {caso}...")
        dir_mod = DIR_FASE1 if caso in ('caso_A', 'caso_B') else DIR_V4
        semilla_ref = SEMILLAS[0]  # seed=30 como referencia

        # Saltar si no existe el modelo (aún no entrenado)
        ruta_pth = os.path.join(dir_mod, f"modelo_{caso}_{m_opt}_seed{semilla_ref}.pth")
        if not os.path.exists(ruta_pth):
            print(f"  AVISO: modelo no encontrado ({ruta_pth}). Saltando.")
            continue

        # Cargar test set
        X_test_raw, gt_test = obtener_test_set(caso, semilla_ref)
        print(f"  Test: {len(gt_test)} muestras")

        # Cargar train set para escalar momentos
        ent_train, _ = cargar_y_preparar(caso)
        if caso in ('caso_A', 'caso_B'):
            X_train_ref = ent_train[:7154]
        else:
            X_train_ref = ent_train[:84000]

        # Escalar si es momentos337
        X_test = escalar_si_momentos(caso, X_train_ref, X_test_raw)
        input_dim = X_test.shape[1]

        # Cargar modelo y predecir
        try:
            modelo = cargar_modelo(caso, m_opt, semilla_ref, input_dim, dir_mod)
        except FileNotFoundError:
            print(f"  AVISO: modelo no encontrado. Saltando.")
            continue
        pred = predecir(modelo, X_test)

        # Métricas agregadas
        errores = np.abs(pred - gt_test)
        errores_rel = np.where(gt_test >= UMBRAL_OBJETO,
                               errores / (gt_test + 1e-12) * 100, np.nan)
        bin_gt  = (gt_test >= UMBRAL_OBJETO).ravel()
        bin_pred = (pred >= UMBRAL_OBJETO).ravel()
        cm = confusion_matrix(bin_gt, bin_pred)

        resultados[caso] = {
            'gt': gt_test, 'pred': pred, 'errores': errores,
            'mape_elemental': np.nanmean(errores_rel, axis=0),
            'rmse_elemental': np.sqrt(np.mean(errores**2, axis=0)),
            'bin_gt': bin_gt, 'bin_pred': bin_pred, 'cm': cm,
        }
        print(f"  MAPE global = {np.nanmean(errores_rel):.2f}%")

    return resultados


# =============================================================================
#  CARGA DE RESULTADOS V5 — por forma individual
# =============================================================================

FORMAS_CSV = {
    'filiforme': (0, 20000), 'concave': (20000, 40000),
    'star': (40000, 60000), 'dominant': (60000, 80000),
    'near_boundary': (80000, 100000),
}
RUTAS_V5 = {
    'adj_mono': 'comparison/new_DBs/v41_objs_todos_432V_adj_mono.csv',
    'custom':   'comparison/new_DBs/v41_objs_todos_208V_500_40.csv',
}

def cargar_forma_v5(nombre_forma, nombre_patron):
    ini, fin = FORMAS_CSV[nombre_forma]
    header = nombre_patron == 'custom'
    df = pd.read_csv(RUTAS_V5[nombre_patron], sep=';', header=0 if header else None)
    filas = df.iloc[ini:fin]
    if nombre_patron == 'adj_mono':
        volt = filas.iloc[:, :N_VOLTAJES_432].values.astype(float)
        sig  = filas.iloc[:, N_VOLTAJES_432:N_VOLTAJES_432+N_SIGMA].values.astype(float)
        cols = None
        ent = construir_entradas_432(volt)
    else:
        volt = filas.iloc[:, :N_VOLTAJES_208].values.astype(float)
        sig  = filas.iloc[:, N_ENTRADA_208:N_ENTRADA_208+N_SIGMA].values.astype(float)
        cols = list(df.columns[:N_VOLTAJES_208]) if header else generar_header_custom_pattern()
        ent = construir_entradas_337(volt, cols)
    return ent, sig, cols

def obtener_test_set_v5(nombre_forma, nombre_patron, semilla=30):
    ent, sig, cols = cargar_forma_v5(nombre_forma, nombre_patron)
    N = len(ent); n_geo = 500; m_x_geo = N // n_geo
    labels = np.repeat(np.arange(n_geo), m_x_geo)
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=semilla)
    idx = np.arange(N)
    _, idx_test = next(sss.split(idx, labels[:N]))
    Xt, Yt = ent[idx_test], sig[idx_test]
    if nombre_patron == 'custom':
        train_end = int(N * 0.7)
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.fit(ent[:train_end, N_VOLTAJES_208 + 1:])
        Xt = Xt.copy()
        Xt[:, N_VOLTAJES_208 + 1:] = scaler.transform(Xt[:, N_VOLTAJES_208 + 1:])
    return Xt, Yt

def cargar_resultados_v5():
    """Lee JSONs de fase5, carga modelos y genera predicciones."""
    import torch
    import torch.nn as nn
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

    resultados = {}
    for forma in FORMAS_V5:
        for patron in PATRONES_V5:
            clave = f"{forma}_{patron}"
            semilla_ref = SEMILLAS_V5[0]
            print(f"\nProcesando {clave} (seed={semilla_ref})...")

            # Cargar test set
            X_test, gt_test = obtener_test_set_v5(forma, patron, semilla_ref)
            print(f"  Test: {len(gt_test)} muestras, {X_test.shape[1]} features")

            # Cargar modelo
            ruta_pth = os.path.join(DIR_FASE5, f"modelo_{forma}_{patron}_seed{semilla_ref}.pth")
            if not os.path.exists(ruta_pth):
                print(f"  AVISO: no encontrado {ruta_pth}")
                continue

            modelo = M1(input_dim=X_test.shape[1])
            modelo.load_state_dict(torch.load(ruta_pth, map_location='cpu'))
            modelo.eval()

            # Predecir
            with torch.no_grad():
                pred = modelo(torch.tensor(X_test).float())
                pred = pred.numpy() * (SIGMA_MAX - SIGMA_MIN) + SIGMA_MIN
            pred = np.clip(pred, SIGMA_MIN, SIGMA_MAX)

            # Métricas
            errores = np.abs(pred - gt_test)
            errores_rel = np.where(gt_test >= UMBRAL_OBJETO,
                                   errores / (gt_test + 1e-12) * 100, np.nan)
            bin_gt  = (gt_test >= UMBRAL_OBJETO).ravel()
            bin_pred = (pred >= UMBRAL_OBJETO).ravel()
            cm = confusion_matrix(bin_gt, bin_pred)

            resultados[clave] = {
                'forma': forma, 'patron': patron,
                'gt': gt_test, 'pred': pred, 'errores': errores,
                'mape_elemental': np.nanmean(errores_rel, axis=0),
                'rmse_elemental': np.sqrt(np.mean(errores**2, axis=0)),
                'bin_gt': bin_gt, 'bin_pred': bin_pred, 'cm': cm,
            }
            mape_g = np.nanmean(errores_rel)
            print(f"  MAPE global = {mape_g:.2f}%")

    return resultados


# ──────────────────────────────────────────────────────────────────────────────
#  GRÁFICO 1: SCATTER σ_real vs σ_pred
# ──────────────────────────────────────────────────────────────────────────────

def grafico_scatter(resultados):
    print("\n[1/5] Scatter σ_real vs σ_pred (hexbin)...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, caso in zip(axes.ravel(), CASOS):
        if caso not in resultados:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center'); continue
        r = resultados[caso]
        gt_all, pred_all = r['gt'].ravel(), r['pred'].ravel()
        hb = ax.hexbin(gt_all, pred_all, gridsize=60, cmap='Blues',
                       bins='log', mincnt=1, alpha=0.8)
        lim = [0, 110]
        ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.5, label='Ideal')
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel('σ real (S/m)'); ax.set_ylabel('σ pred (S/m)')
        ax.set_title(f"{ETIQ[caso]}  (ρ={np.corrcoef(gt_all, pred_all)[0,1]:.3f})", fontsize=10)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        plt.colorbar(hb, ax=ax, label='log10(n)', fraction=0.05)
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '01_scatter_pred_vs_true.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")


# ──────────────────────────────────────────────────────────────────────────────
#  GRÁFICO 2: MAPA DE ERROR EN MESH
# ──────────────────────────────────────────────────────────────────────────────

def grafico_mesh(resultados):
    print("\n[2/5] Mapa de error en mesh...")
    mesh = sio.loadmat('elems_mesh.mat')
    nodos = sio.loadmat('nodos_mesh.mat')
    elems = mesh['elems'] - 1  # MATLAB→0-index
    nodos_xy = nodos['nodes']

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, caso in zip(axes.ravel(), CASOS):
        if caso not in resultados:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center'); continue
        mape_elem = resultados[caso]['mape_elemental']
        triang = tri.Triangulation(nodos_xy[:, 0], nodos_xy[:, 1], elems)
        tcf = ax.tripcolor(triang, mape_elem, shading='flat',
                           cmap='RdYlGn_r', vmin=0, vmax=50)
        ax.triplot(triang, 'k-', lw=0.15, alpha=0.3)
        ax.set_title(f"{ETIQ[caso]}\nMAPE medio = {np.nanmean(mape_elem):.1f}%",
                     fontsize=9)
        ax.set_aspect('equal'); ax.axis('off')
        plt.colorbar(tcf, ax=ax, fraction=0.05, label='MAPE (%)')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '02_mapa_error_mesh.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")


# ──────────────────────────────────────────────────────────────────────────────
#  GRÁFICO 3: BARRAS COMPARATIVAS A vs B, C vs D
# ──────────────────────────────────────────────────────────────────────────────

def grafico_barras(resultados):
    print("\n[3/5] Barras comparativas...")
    metricas = ['MAPE (%)', 'RMSE', 'MAE', 'R²', 'Acc (%)', 'κ']
    # Calcular métricas agregadas
    def calc_met(r):
        mape = np.nanmean(np.where(r['gt'] >= UMBRAL_OBJETO,
                            np.abs(r['pred'] - r['gt']) / (r['gt'] + 1e-12) * 100, np.nan))
        rmse = np.sqrt(np.mean((r['pred'] - r['gt'])**2))
        mae  = np.mean(np.abs(r['pred'] - r['gt']))
        r2   = 1 - np.sum((r['gt'] - r['pred'])**2) / np.sum((r['gt'] - r['gt'].mean())**2)
        acc  = np.mean(r['bin_gt'] == r['bin_pred']) * 100
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(r['bin_gt'], r['bin_pred'])
        return [mape, rmse, mae, r2, acc, kappa]

    vals = {}
    for caso in CASOS:
        if caso in resultados:
            vals[caso] = calc_met(resultados[caso])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for idx, (par, tit) in enumerate([(['caso_A', 'caso_B'], 'Original (A vs B)'),
                                       (['caso_C', 'caso_D'], 'Sintético (C vs D)')]):
        ax = axes[idx]
        x = np.arange(len(metricas))
        w = 0.35
        for j, caso in enumerate(par):
            if caso in vals:
                ax.bar(x + j*w - w/2, vals[caso], w, label=ETIQ[caso], color=COLORES[caso])
        ax.set_xticks(x); ax.set_xticklabels(metricas, fontsize=8)
        ax.set_title(tit); ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '03_barras_comparativas.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")


# ──────────────────────────────────────────────────────────────────────────────
#  GRÁFICO 4: DISTRIBUCIÓN MAPE ELEMENTAL
# ──────────────────────────────────────────────────────────────────────────────

def grafico_distribucion(resultados):
    print("\n[4/5] Distribución MAPE elemental...")
    fig, ax = plt.subplots(figsize=(10, 5))
    data = []
    pos = []
    for i, caso in enumerate(CASOS):
        if caso in resultados:
            mape = resultados[caso]['mape_elemental']
            # Quitar NaN (elementos fondo sin objeto en test)
            mape_clean = mape[~np.isnan(mape)]
            data.append(mape_clean)
            pos.append(i)
    bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True,
                    showfliers=False)
    for patch, caso in zip(bp['boxes'], [c for c in CASOS if c in resultados]):
        patch.set_facecolor(COLORES[caso]); patch.set_alpha(0.7)
    ax.set_xticks(pos)
    ax.set_xticklabels([ETIQ[c] for c in CASOS if c in resultados], fontsize=8)
    ax.set_ylabel('MAPE elemental (%)'); ax.grid(True, alpha=0.3, axis='y')
    ax.set_title('Distribución de MAPE por elemento (844 elementos)')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '04_distribucion_mape.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")


# ──────────────────────────────────────────────────────────────────────────────
#  GRÁFICO 5: MATRIZ DE CONFUSIÓN
# ──────────────────────────────────────────────────────────────────────────────

def grafico_confusion(resultados):
    print("\n[5/5] Matriz de confusión...")
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for ax, caso in zip(axes.ravel(), CASOS):
        if caso not in resultados:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center'); continue
        cm = resultados[caso]['cm']
        disp = ConfusionMatrixDisplay(cm, display_labels=['Fondo', 'Objeto'])
        disp.plot(ax=ax, colorbar=False, cmap='Blues', values_format='d')
        ax.set_title(ETIQ[caso], fontsize=9)
        ax.set_xlabel('Predicho'); ax.set_ylabel('Real')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '05_matriz_confusion.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")


# =============================================================================
#  GRÁFICOS V5
# =============================================================================

def grafico_scatter_v5(resultados):
    print("\n[1/5] Scatter σ_real vs σ_pred (V5)...")
    fig, axes = plt.subplots(len(FORMAS_V5), len(PATRONES_V5), figsize=(12, 20))
    for i, forma in enumerate(FORMAS_V5):
        for j, patron in enumerate(PATRONES_V5):
            ax = axes[i][j]
            clave = f"{forma}_{patron}"
            if clave not in resultados:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center'); continue
            r = resultados[clave]
            gt_all, pred_all = r['gt'].ravel(), r['pred'].ravel()
            hb = ax.hexbin(gt_all, pred_all, gridsize=50, cmap='Blues',
                           bins='log', mincnt=1, alpha=0.8)
            lim = [0, 110]
            ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.5)
            ax.set_xlim(lim); ax.set_ylim(lim)
            ax.set_xlabel('σ real (S/m)'); ax.set_ylabel('σ pred (S/m)')
            ax.set_title(f"{FORMA_ETIQ[forma]} / {PATRON_ETIQ_V5[patron]}  "
                         f"(ρ={np.corrcoef(gt_all, pred_all)[0,1]:.3f})", fontsize=9)
            ax.grid(True, alpha=0.3); ax.set_aspect('equal')
            plt.colorbar(hb, ax=ax, fraction=0.05)
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA5, 'v5_01_scatter.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")

def grafico_mesh_v5(resultados):
    print("\n[2/5] Mapa de error en mesh (V5)...")
    mesh = sio.loadmat('elems_mesh.mat')
    nodos = sio.loadmat('nodos_mesh.mat')
    elems = mesh['elems'] - 1
    nodos_xy = nodos['nodes']
    fig, axes = plt.subplots(len(FORMAS_V5), len(PATRONES_V5), figsize=(12, 20))
    for i, forma in enumerate(FORMAS_V5):
        for j, patron in enumerate(PATRONES_V5):
            ax = axes[i][j]
            clave = f"{forma}_{patron}"
            if clave not in resultados:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center'); continue
            mape_elem = resultados[clave]['mape_elemental']
            triang = tri.Triangulation(nodos_xy[:, 0], nodos_xy[:, 1], elems)
            tcf = ax.tripcolor(triang, mape_elem, shading='flat',
                               cmap='RdYlGn_r', vmin=0, vmax=50)
            ax.triplot(triang, 'k-', lw=0.15, alpha=0.3)
            ax.set_title(f"{FORMA_ETIQ[forma]} / {PATRON_ETIQ_V5[patron]}\n"
                         f"MAPE medio = {np.nanmean(mape_elem):.1f}%", fontsize=8)
            ax.set_aspect('equal'); ax.axis('off')
            plt.colorbar(tcf, ax=ax, fraction=0.05, label='MAPE (%)')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA5, 'v5_02_mapa_error_mesh.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")

def grafico_barras_v5(resultados):
    print("\n[3/5] Barras comparativas (V5)...")
    nombres_met = ['MAPE (%)', 'RMSE', 'MAE', 'R²', 'Acc (%)', 'κ']
    def calc_met(r):
        mape = np.nanmean(np.where(r['gt'] >= UMBRAL_OBJETO,
                            np.abs(r['pred'] - r['gt']) / (r['gt'] + 1e-12) * 100, np.nan))
        rmse = np.sqrt(np.mean((r['pred'] - r['gt'])**2))
        mae  = np.mean(np.abs(r['pred'] - r['gt']))
        r2   = 1 - np.sum((r['gt'] - r['pred'])**2) / np.sum((r['gt'] - r['gt'].mean())**2)
        acc  = np.mean(r['bin_gt'] == r['bin_pred']) * 100
        kappa = cohen_kappa_score(r['bin_gt'], r['bin_pred'])
        return [mape, rmse, mae, r2, acc, kappa]

    vals = {}
    for clave, r in resultados.items():
        vals[clave] = calc_met(r)

    fig, axes = plt.subplots(len(FORMAS_V5), 1, figsize=(10, 16))
    for i, forma in enumerate(FORMAS_V5):
        ax = axes[i]
        x = np.arange(len(nombres_met)); w = 0.35
        for j, patron in enumerate(PATRONES_V5):
            clave = f"{forma}_{patron}"
            if clave in vals:
                ax.bar(x + j*w - w/2, vals[clave], w,
                       label=PATRON_ETIQ_V5[patron], color=COLORES_PATRON[patron])
        ax.set_xticks(x); ax.set_xticklabels(nombres_met, fontsize=8)
        ax.set_title(FORMA_ETIQ[forma]); ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA5, 'v5_03_barras_comparativas.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")

def grafico_distribucion_v5(resultados):
    print("\n[4/5] Distribución MAPE elemental (V5)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for j, patron in enumerate(PATRONES_V5):
        ax = axes[j]
        data = []; pos = []
        for i, forma in enumerate(FORMAS_V5):
            clave = f"{forma}_{patron}"
            if clave not in resultados: continue
            mape_c = resultados[clave]['mape_elemental']
            mape_c = mape_c[~np.isnan(mape_c)]
            data.append(mape_c); pos.append(i)
        bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True, showfliers=False)
        for patch, forma in zip(bp['boxes'], [f for f in FORMAS_V5 if f"{f}_{patron}" in resultados]):
            patch.set_facecolor(COLORES_FORMA[forma]); patch.set_alpha(0.7)
        ax.set_xticks(pos)
        ax.set_xticklabels([FORMA_ETIQ[f] for f in FORMAS_V5 if f"{f}_{patron}" in resultados], fontsize=8)
        ax.set_ylabel('MAPE elemental (%)'); ax.grid(True, alpha=0.3, axis='y')
        ax.set_title(f'Patrón {PATRON_ETIQ_V5[patron]}')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA5, 'v5_04_distribucion_mape.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")

def grafico_confusion_v5(resultados):
    print("\n[5/5] Matriz de confusión (V5)...")
    fig, axes = plt.subplots(len(FORMAS_V5), len(PATRONES_V5), figsize=(10, 18))
    for i, forma in enumerate(FORMAS_V5):
        for j, patron in enumerate(PATRONES_V5):
            ax = axes[i][j]
            clave = f"{forma}_{patron}"
            if clave not in resultados:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center'); continue
            cm = resultados[clave]['cm']
            disp = ConfusionMatrixDisplay(cm, display_labels=['Fondo', 'Objeto'])
            disp.plot(ax=ax, colorbar=False, cmap='Blues', values_format='d')
            ax.set_title(f"{FORMA_ETIQ[forma]} / {PATRON_ETIQ_V5[patron]}", fontsize=8)
            ax.set_xlabel('Predicho'); ax.set_ylabel('Real')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA5, 'v5_05_matriz_confusion.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  → {ruta}")


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualización de resultados EIT')
    parser.add_argument('--v5', action='store_true', help='Visualizar experimentos V5 (por forma)')
    args = parser.parse_args()

    if args.v5:
        os.makedirs(DIR_SALIDA5, exist_ok=True)
        print("=" * 60)
        print("VISUALIZACIÓN DE RESULTADOS EIT — V5 (por forma)")
        print("=" * 60)
        resultados = cargar_resultados_v5()
        if not resultados:
            print("ERROR: No hay resultados V5. Ejecuta run_eit_experiments_v5.py primero.")
            exit(1)
        grafico_scatter_v5(resultados)
        grafico_mesh_v5(resultados)
        grafico_barras_v5(resultados)
        grafico_distribucion_v5(resultados)
        grafico_confusion_v5(resultados)
        print(f"\n{'='*60}")
        print(f"5 gráficos V5 generados en: {DIR_SALIDA5}/")
        print(f"{'='*60}")
    else:
        os.makedirs(DIR_SALIDA, exist_ok=True)
        print("=" * 60)
        print("VISUALIZACIÓN DE RESULTADOS EIT — V4 (casos A/B/C/D)")
        print("=" * 60)
        resultados = cargar_resultados()
        if not resultados:
            print("ERROR: No hay resultados. Ejecuta run_eit_experiments_v4.py primero.")
            exit(1)
        grafico_scatter(resultados)
        grafico_mesh(resultados)
        grafico_barras(resultados)
        grafico_distribucion(resultados)
        grafico_confusion(resultados)
        print(f"\n{'='*60}")
        print(f"5 gráficos generados en: {DIR_SALIDA}/")
        print(f"{'='*60}")
