"""
eit_utils.py — Helpers compartidos del pipeline EIT (Fases 1-4).
"""
import os
import numpy as np
import pandas as pd
import scipy.stats as stats
from collections import defaultdict
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, cohen_kappa_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.utils.data

SIGMA_MIN, SIGMA_MAX = 1.0, 100.0
UMBRAL_OBJETO = 40.0
N_SIGMA = 844
N_VOLTAJES_432 = 432
N_VOLTAJES_208 = 208
N_ENTRADA_208 = 209
COL_INI_MOM = N_VOLTAJES_208 + 1
N_VOLTAJES_432 = 432
N_VOLTAJES_208 = 208
N_ENTRADA_208 = 209

# Rutas absolutas a datasets (funcionan desde cualquier directorio)
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_UTILS_DIR)  # src/
DATASET_A = os.path.join(_BASE_DIR, 'pipeline', 'datasets', 'caso_A_original_adj_mono.csv')
DATASET_B = os.path.join(_BASE_DIR, 'pipeline', 'datasets', 'caso_B_original_custom.csv')
DATASET_C = os.path.join(_BASE_DIR, 'pipeline', 'datasets', 'caso_C_sintetico_adj_mono.csv')
DATASET_D = os.path.join(_BASE_DIR, 'pipeline', 'datasets', 'caso_D_sintetico_custom.csv')

# Orden de las 6 formas en C/D (filas contiguas de 20k cada una)
FORMAS = ['filiforme', 'concave', 'star', 'dominant', 'near_boundary', 'close_pair']
FILAS_POR_FORMA = 20000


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


# ---------- Carga ----------
def cargar_caso_A():
    df = pd.read_csv(DATASET_A, sep=';', header=None)
    volt = df.iloc[:, :N_VOLTAJES_432].values.astype(float)
    sig = df.iloc[:, N_VOLTAJES_432:N_VOLTAJES_432 + N_SIGMA].values.astype(float)
    return volt, sig


def cargar_caso_C(n_filas=None):
    df = pd.read_csv(DATASET_C, sep=';', header=None)
    if n_filas is not None:
        df = df.iloc[:n_filas]
    volt = df.iloc[:, :N_VOLTAJES_432].values.astype(float)
    sig = df.iloc[:, N_VOLTAJES_432:N_VOLTAJES_432 + N_SIGMA].values.astype(float)
    return volt, sig


def cargar_caso_B():
    df = pd.read_csv(DATASET_B, sep=';', header=None)
    volt = df.iloc[:, :N_VOLTAJES_208].values.astype(float)
    sig = df.iloc[:, N_VOLTAJES_208:N_VOLTAJES_208 + N_SIGMA].values.astype(float)
    return volt, sig


def cargar_caso_D(n_filas=None):
    df = pd.read_csv(DATASET_D, sep=';', header=0)
    if n_filas is not None:
        df = df.iloc[:n_filas]
    volt = df.iloc[:, :N_VOLTAJES_208].values.astype(float)
    # D regenerado SIN NormaL2: sigma empieza en col 208
    sig = df.iloc[:, N_VOLTAJES_208:N_VOLTAJES_208 + N_SIGMA].values.astype(float)
    return volt, sig


# ---------- Features 432V ----------
def construir_entradas_432(volt):
    v_min, v_max = volt.min(axis=1, keepdims=True), volt.max(axis=1, keepdims=True)
    return (volt - v_min) / (v_max - v_min + 1e-12)


# ---------- Features 337 (custom: v_norm + L2 + momentos) ----------
def construir_entradas_337(volt, cols):
    v_min, v_max = volt.min(axis=1, keepdims=True), volt.max(axis=1, keepdims=True)
    v_norm = (volt - v_min) / (v_max - v_min + 1e-12)
    l2 = np.linalg.norm(volt, axis=1)
    g_par, g_elec, par_ord, elec_ord = construir_grupos(cols)
    return np.concatenate([v_norm, l2.reshape(-1, 1),
                           calcular_momentos(volt, g_par, par_ord),
                           calcular_momentos(volt, g_elec, elec_ord)], axis=1)


def cargar_y_preparar(caso):
    """Carga features + sigmas de un caso. Retorna (X, sig) con shapes listos."""
    if caso in ('caso_A', 'caso_C'):
        volt, sig = cargar_caso_A() if caso == 'caso_A' else cargar_caso_C()
        return construir_entradas_432(volt), sig
    else:
        volt, sig = cargar_caso_B() if caso == 'caso_B' else cargar_caso_D()
        cols = generar_header_custom_pattern()
        return construir_entradas_337(volt, cols), sig


# ---------- Split estratificado por geometria (C/D) ----------
def split_estratificado(n, seed, test_size=1533/10220, val_size=1533/10220, n_geo_por_forma=500):
    """
    Split estratificado C/D replicando proporciones exactas de A/B por forma.
    A/B: train=7154, val=1533, test=1533 (total 10220).
    C/D: 6 formas → por forma: train=7154, val=1533, test=1533.
    Total C/D: train=42924, val=9198, test=9198.
    """
    import numpy as np
    
    filas_por_geo = n // (6 * n_geo_por_forma)  # 40
    n_formas = 6
    n_por_forma = n // n_formas  # 20000
    
    # Usar exactamente los mismos conteos que A/B
    n_train_forma = 7154
    n_val_forma = 1533
    n_test_forma = 1533
    n_total_forma = n_train_forma + n_val_forma + n_test_forma  # 10220
    
    idx_all = []
    for f in range(n_formas):
        base = f * n_por_forma
        idx_forma = np.arange(base, base + n_por_forma)
        # Tomar solo los primeros n_total_forma de cada forma (20000 → 10220)
        idx_forma = idx_forma[:n_total_forma]
        
        # Split determinista por forma: primero train, luego val, luego test
        # Usar seed + forma para reproducibilidad
        rng = np.random.RandomState(seed * 100 + f)
        rng.shuffle(idx_forma)
        
        idx_train = idx_forma[:n_train_forma]
        idx_val = idx_forma[n_train_forma:n_train_forma + n_val_forma]
        idx_test = idx_forma[n_train_forma + n_val_forma:]
        
        idx_all.append((idx_train, idx_val, idx_test))
    
    idx_train = np.concatenate([x[0] for x in idx_all])
    idx_val = np.concatenate([x[1] for x in idx_all])
    idx_test = np.concatenate([x[2] for x in idx_all])
    
    # Shuffle global manteniendo seed
    rng_global = np.random.RandomState(seed)
    rng_global.shuffle(idx_train)
    rng_global.shuffle(idx_val)
    rng_global.shuffle(idx_test)
    
    return idx_train, idx_val, idx_test


def obtener_splits(caso, semilla, n):
    """Obtiene splits train/val/test para un caso dado."""
    if caso in ('caso_A', 'caso_B'):
        return split_fijo_paper(n)
    return split_estratificado(n, semilla)


def preparar_features_test(caso, semilla):
    """Retorna (X_test_preprocesado, idx_test, gt_test) reproduciendo Fase 2."""
    from sklearn.preprocessing import StandardScaler
    X, sig = cargar_y_preparar(caso)
    idx_tr, _, idx_te = obtener_splits(caso, semilla, len(X))
    X_te = X[idx_te]
    if caso in ('caso_B', 'caso_D'):
        scaler = StandardScaler()
        scaler.fit(X[idx_tr][:, COL_INI_MOM:])
        X_te = X_te.copy()
        X_te[:, COL_INI_MOM:] = scaler.transform(X_te[:, COL_INI_MOM:])
    return X_te, idx_te, sig[idx_te]


class PaperANN(nn.Module):
    """
    Arquitectura ANN del paper original:
    - 1 hidden layer con 369 neuronas
    - ReLU en hidden layer
    - Output activation configurable (Tanh para paper, ReLU para comparación)
    - Input: 432 (voltajes normalizados caso A)
    - Output: 844 (sigmas escaladas)
    """
    
    def __init__(self, input_dim: int = 432, hidden_dim: int = 369, 
                 output_dim: int = 844, output_activation: str = 'tanh'):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_dim, output_dim)
        
        if output_activation.lower() == 'tanh':
            self.output_act = nn.Tanh()
        elif output_activation.lower() == 'relu':
            self.output_act = nn.ReLU()
        else:
            raise ValueError(f"Activación no soportada: {output_activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.hidden(x))
        x = self.output_act(self.output(x))
        return x


def cargar_modelo_paper_ann(model_path: str, input_dim: int = 432, output_dim: int = 844, output_activation: str = 'relu'):
    """Carga un modelo PaperANN entrenado."""
    modelo = PaperANN(input_dim=input_dim, hidden_dim=369, output_dim=output_dim, output_activation=output_activation)
    modelo.load_state_dict(torch.load(model_path, map_location='cpu'))
    return modelo


def escalar_momentos(X_train, X_val, X_test, col_ini=N_VOLTAJES_208 + 1):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    Xtr = X_train.copy(); Xvl = X_val.copy(); Xte = X_test.copy()
    Xtr[:, col_ini:] = scaler.fit_transform(X_train[:, col_ini:])
    Xvl[:, col_ini:] = scaler.transform(X_val[:, col_ini:])
    Xte[:, col_ini:] = scaler.transform(X_test[:, col_ini:])
    return Xtr, Xvl, Xte


# ---------- Arquitectura M_opt (M1) ----------
def construir_arq_m1(input_dim, output_dim=844):
    return nn.Sequential(
        nn.Linear(input_dim, 512), nn.ReLU(),
        nn.Linear(512, 1024), nn.ReLU(),
        nn.Linear(1024, 1024), nn.ReLU(),
        nn.Linear(1024, output_dim), nn.ReLU(),
    )


# ---------- Target sigma ----------
def scale_sigma(s):
    return (s - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)


def unscale_sigma(s):
    return s * (SIGMA_MAX - SIGMA_MIN) + SIGMA_MIN


# ---------- Split fijo del paper (Caso A y B) ----------
def split_fijo_paper(n=10220):
    idx = np.arange(n)
    return idx[:7154], idx[7154:8687], idx[8687:]


# ---------- Modelo y entrenamiento ----------
def make_loader(X, Y, shuffle, batch_size=32):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X).float(), torch.tensor(Y).float())
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def entrenar(modelo, train_loader, val_loader, optimizador, scheduler, criterio, n_epocas=250):
    hist_train, hist_val, hist_lr = [], [], []
    for epoca in range(1, n_epocas + 1):
        modelo.train()
        tot_t = 0.0
        for X_b, Y_b in train_loader:
            optimizador.zero_grad()
            loss = criterio(modelo(X_b), Y_b)
            loss.backward()
            optimizador.step()
            tot_t += loss.item()
        modelo.eval()
        tot_v = 0.0
        with torch.no_grad():
            for X_b, Y_b in val_loader:
                tot_v += criterio(modelo(X_b), Y_b).item()
        lt, lv = tot_t / len(train_loader), tot_v / len(val_loader)
        scheduler.step(lv)
        hist_train.append(lt); hist_val.append(lv)
        hist_lr.append(optimizador.param_groups[0]['lr'])
    return hist_train, hist_val, hist_lr


def predecir(modelo, X):
    modelo.eval()
    with torch.no_grad():
        pred = modelo(torch.tensor(X).float()).numpy()
    return np.clip(unscale_sigma(pred), SIGMA_MIN, SIGMA_MAX)


# ---------- Metricas ----------
def calcular_metricas(gt_array, pred_array):
    mse = mean_squared_error(gt_array, pred_array)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(gt_array, pred_array)
    r2 = r2_score(gt_array, pred_array)

    mape_m = np.zeros(len(gt_array))
    for i in range(len(gt_array)):
        mask = gt_array[i] >= UMBRAL_OBJETO
        if mask.sum() == 0:
            mape_m[i] = np.nan
            continue
        mape_m[i] = np.mean(np.abs(pred_array[i, mask] - gt_array[i, mask]) / gt_array[i, mask]) * 100.0

    bin_gt = (gt_array >= UMBRAL_OBJETO).ravel()
    bin_pred = (pred_array >= UMBRAL_OBJETO).ravel()
    return {
        'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2),
        'mape_media': float(np.nanmean(mape_m)),
        'mape_std': float(np.nanstd(mape_m)),
        'accuracy': float(accuracy_score(bin_gt, bin_pred) * 100.0),
        'kappa': float(cohen_kappa_score(bin_gt, bin_pred)),
        'n_muestras': int(len(gt_array)),
    }