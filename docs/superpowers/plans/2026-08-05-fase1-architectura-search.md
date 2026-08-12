# Fase 1 — Búsqueda de Arquitectura EIT (M1–M3 sobre Caso A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear y ejecutar el script `pipeline/run_fase1_arq.py` que entrena las arquitecturas M1, M2, M3 sobre el Caso A (3 semillas cada una = 9 entrenamientos), selecciona `M_opt` por MAPE_objeto de **validación**, y hace un sanity-check de `M_opt` sobre un subconjunto del Caso C. El plan se DETIENE tras producir `resumen_arquitecturas.csv` y `sanity_check_C.json` — la decisión de `M_opt` la toma el humano.

**Architecture:** Un solo script ejecutable (`run_fase1_arq.py`) que divide claramente en: carga/preprocesamiento de datos, definición de arquitecturas M1–M3, entrenamiento genérico, cálculo de métricas, y salida en JSON/CSV. Se apoya en helpers reutilizables que también usarán las fases 2 y 3.

**Tech Stack:** Python 3.12, PyTorch 2.13.0+cu130, scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.1. Venv: `/home/jhonegarcia/Documents/EIT_project/.eitenv/bin/python`.

## Global Constraints

- Venv de ejecución: `/home/jhonegarcia/Documents/EIT_project/.eitenv/bin/python`
- Working dir de ejecución: `/home/jhonegarcia/Documents/EIT_project/src`
- Datasets en `pipeline/datasets/` — los scripts se ejecutan desde `src/`.
- Caso A `/ sin header`, `header=';'`. Caso C sin header, `;`. Caso B/D (no usados en Fase 1) tienen header solo D.
- **Nunca usar NormaL2 precalculada**; recalcular con `np.linalg.norm`.
- Target σ: `scale_sigma(s)=(s-1)/99`, `unscale_sigma(s)=s*99+1`.
- Salida de red: ReLU + `np.clip(pred, 1.0, 100.0)` tras desescalar.
- Metricas: RMSE, MAE, MAPE_objeto (solo σ_real≥40, excluir NaN), Accuracy y Cohen's κ (umbral 40).
- Split fijo A: train 0–7153, val 7154–8686, test 8687–10219.
- Semillas: `[30, 150, 600]`. Batch 32, épocas 250, AdamW(lr=1e-3, weight_decay=1e-4), ReduceLROnPlateau(patience=10, factor=0.1, min_lr=1e-6), MSELoss sobre σ normalizada [0,1].
- Activación ReLU en capas ocultas Y salida (todas las arquitecturas).
- Output dir: `pipeline/resultados_fase1/` (creado por el script).
- Fase 2 NO se ejecuta hasta que el humano apruebe tras ver `resumen_arquitecturas.csv` y `sanity_check_C.json`.

---

### Task 1: Script Fase 1 — estruestrucación y arquitecturas M1–M3

**Files:**
- Create: `pipeline/run_fase1_arq.py`
- Create: `pipeline/eit_utils.py` (helpers reutilizables: carga, features 432, target scaling, métricas, split fijo)

**Interfaces:**
- Consumes: `pipeline/datasets/caso_A_original_adj_mono.csv`, `pipeline/malla/*.mat` (malla no usada en Fase 1)
- Produces (módulos que usará la Fase 1 y también Fase 2/3):
  - `eit_utils.cargar_caso_A()` → `(volt: np.ndarray (10220,432), sig: np.ndarray (10220,844))`
  - `eit_utils.construir_entradas_432(volt)` → `(10220,432)` MinMax por fila
  - `eit_utils.scale_sigma(s)`, `eit_utils.unscale_sigma(s)`
  - `eit_utils.split_fijo_paper(n=10220)` → `(idx_train, idx_val, idx_test)`
  - `eit_utils.calcular_metricas(gt, pred)` → `dict` con keys `rmse, mae, mape_media, r2, accuracy, kappa`
  - `eit_utils.entrenar(modelo, train_loader, val_loader, ...)` → `(hist_train, hist_val, hist_lr)`
  - `eit_utils.predecir(modelo, X)` → σ físicas clip [1,100]

- [ ] **Step 1: Crear `pipeline/eit_utils.py`**

```python
"""
eit_utils.py — Helpers compartidos del pipeline EIT (Fases 1-4).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, cohen_kappa_score,
)
import torch
import torch.nn as nn

SIGMA_MIN, SIGMA_MAX = 1.0, 100.0
UMBRAL_OBJETO = 40.0
N_SIGMA = 844
N_VOLTAJES_432 = 432

DATASET_A = 'pipeline/datasets/caso_A_original_adj_mono.csv'
DATASET_C = 'pipeline/datasets/caso_C_sintetico_adj_mono.csv'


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


# ---------- Features 432V ----------
def construir_entradas_432(volt):
    v_min, v_max = volt.min(axis=1, keepdims=True), volt.max(axis=1, keepdims=True)
    return (volt - v_min) / (v_max - v_min + 1e-12)


# ---------- Target σ ----------
def scale_sigma(s):
    return (s - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)


def unscale_sigma(s):
    return s * (SIGMA_MAX - SIGMA_MIN) + SIGMA_MIN


# ---------- Split fijo del paper (Caso A y B) ----------
def split_fijo_paper(n=10220):
    idx = np.arange(n)
    return idx[:7154], idx[7154:8686], idx[8687:]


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


# ---------- Métricas ----------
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
```

- [ ] **Step 2: Crear `pipeline/run_fase1_arq.py`**

```python
#!/usr/bin/env python3
"""
run_fase1_arq.py — Búsqueda de arquitectura (M1, M2, M3) sobre Caso A.
3 arquitecturas x 3 semillas (30,150,600) = 9 entrenamientos.
Selección por MAPE_objeto de VALIDACION (no test).
Tras elegir M_opt (decisión humana), hace sanity-check de M_opt sobre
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
    scale_sigma, split_fijo_paper,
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

# Sanity-check en C: primeras 20000 filas (1 forma), 30 épocas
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

    # MAPE_objeto de VALIDACION (criterio de selección)
    pred_val = predecir(modelo, X_val)
    met_val = calcular_metricas(Y_val * (SIGMA_MAX_SIGMA) if False else _unscale_for_val(Y_val), pred_val)

    return {
        'mejor_val_loss': mejor_val_loss,
        'epoca_mejor_val': epoca_mejor,
        'val_loss_final': val_loss_final,
        'metricas_val': met_val,
        'metricas_test': met_test,
        'hist_val_loss': hist_val,
    }


def _unscale_for_val(Y_val_norm):
    from eit_utils import unscale_sigma
    return unscale_sigma(Y_val_norm)


# Mapeo de constantes para validación (evita import circular)
SIGMA_MAX_SIGMA = 100.0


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

    resumen = []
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

            # Guardar JSON del experimento (sin hist_val_loss para no inflar)
            exp = {k: v for k, v in r.items() if k != 'hist_val_loss'}
            with open(os.path.join(DIR_SALIDA, f"experimento_{key}.json"), 'w') as f:
                json.dump(exp, f, indent=2)

    # Resumen por arquitectura (val MAPE_objeto promedio)
    print("\n" + "=" * 60)
    print("RESUMEN POR ARQUITECTURA (val MAPE_objeto %, media±std sobre 3 seeds)")
    print("=" * 60)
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

    import pandas as pd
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
    print("  -> 'leave la decision de M_opt al humano. FASE 2 NO se ejecuta hasta aprobacion.'")


def sanity(nombre_arq):
    print(f"  Cargando subconjunto de Caso C ({SANITY_N_FILAS} filas, 30 epocas)...")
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
    from eit_utils import unscale_sigma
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
```

- [ ] **Step 3: Revisar/debug** — el bloque `entrenar_y_metricas` tenía una expresión redundante con `_unscale_for_val` y `SIGMA_MAX_SIGMA`. Reemplazar el cálculo de `met_val` por:

```python
    # MAPE_objeto de VALIDACION (criterio de selección) — usando σ físicas
    from eit_utils import unscale_sigma
    pred_val = predecir(modelo, X_val)
    gt_val = unscale_sigma(Y_val)
    met_val = calcular_metricas(gt_val, pred_val)
```

y eliminar `_unscale_for_val` y `SIGMA_MAX_SIGMA` (no son necesarios).

- [ ] **Step 4: Verificar sintaxis**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import ast; ast.parse(open('pipeline/run_fase1_arq.py').read()); print('OK sintaxis')"`
Expected: `OK sintaxis`

- [ ] **Step 5: Commit**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/eit_utils.py pipeline/run_fase1_arq.py
git commit -m "feat: add EIT Fase 1 architecture search (M1-M3 on Caso A)"
```

---

### Task 2: Ejecutar Fase 1 (9 entrenamientos + sanity-check)

**Files:**
- Run: `pipeline/run_fase1_arq.py`

**Interfaces:**
- Consumes: `eit_utils` (Task 1)
- Produces: `pipeline/resultados_fase1/experimento_*.json` (9), `resumen_arquitecturas.csv`, `sanity_check_C.json`

- [ ] **Step 1: Ejecutar en background con log**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
mkdir -p pipeline/resultados_fase1
setsid nohup ../.eitenv/bin/python pipeline/run_fase1_arq.py > pipeline/resultados_fase1/fase1.log 2>&1 < /dev/null &
echo "PID: $!"
```

- [ ] **Step 2: Verificar arranque sano**

```bash
sleep 20
tail -20 /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase1/fase1.log
ps aux | grep run_fase1_arq | grep -v grep
```
Expected: proceso vivo, log mostrando carga de Caso A y primeros entrenamientos sin errores de traceback.

- [ ] **Step 3: Comprobar progreso en checkpoints**

El script NO tiene checkpoints de entrenamiento por época; completará JSON por experimento. Verificar aparición de archivos:

```bash
ls -la /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase1/*.json
```
Expected: aparecen `experimento_M1_seed30.json`, etc. a medida que termina cada uno.

- [ ] **Step 4: Verificar finalización**

Esperar a que el proceso termine (log muestra "FASE 1 COMPLETA"). Confirmar salidas:
```bash
ls -la /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase1/
ps aux | grep run_fase1_arq | grep -v grep  # debe estar vacío
```
Expected: 9 `experimento_*.json` + `resumen_arquitecturas.csv` + `sanity_check_C.json`, proceso terminado.

---

### Task 3: Presentar resultados y DETENERSE para decisión humana

**Files:**
- Read: `pipeline/resultados_fase1/resumen_arquitecturas.csv`
- Read: `pipeline/resultados_fase1/sanity_check_C.json`

**Interfaces:**
- Consumes: salidas de Task 2
- Produces: reporte para el humano (sin código adicional)

- [ ] **Step 1: Leer `resumen_arquitecturas.csv` y `sanity_check_C.json`**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
column -s, -t pipeline/resultados_fase1/resumen_arquitecturas.csv
python3 -c "import json; print(json.dumps(json.load(open('pipeline/resultados_fase1/sanity_check_C.json')), indent=2))"
```

- [ ] **Step 2: Presentar al humano una tabla con:**
  - val MAPE_objeto (media±std) por arquitectura M1/M2/M3
  - test MAPE_objeto (referencia) por arquitectura
  - resultado del sanity-check de M_opt en C (val loss decreciente?, MAPE_objeto en C)
- [ ] **Step 3: DETENER.** NO iniciar Fase 2. Dejar que el humano decida `M_opt`.
   Si el humano pide ajustar arquitecturas o re-ejecutar, revisar/editar `run_fase1_arq.py` y repetir Task 2.