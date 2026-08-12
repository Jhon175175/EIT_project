# Fase 4 — Visualización de Resultados EIT (script `run_fase4_viz.py`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear y ejecutar `pipeline/run_fase4_viz.py` que genera 6 figuras en `pipeline/resultados_fase4/` reutilizando los modelos M1 de Fase 2 (seed 30 de referencia para cada caso): scatter σ_real vs σ_pred, mapa de error MAPE en la malla FEM, barras comparativas, distribución MAPE elemental, matriz de confusión, y desglose por forma de MAPE en C/D.

**Architecture:** Un script que adapta la lógica de `legado/viz_resultados.py` a las rutas nuevas (`pipeline/resultados_fase2/`, `pipeline/malla/`, `pipeline/datasets/`). Reutiliza `eit_utils` para carga/features/splits/métricas y `run_fase3_eval.preparar_features_test + cargar_modelo` para reproducir exactamente el test de seed 30. Solo carga (sin reentrenar), calcula errores por elemento y guarda PNG.

**Tech Stack:** Python 3.12, PyTorch 2.13.0+cu130, scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.1, matplotlib 3.11.1, scipy (io). Venv: `/home/jhonegarcia/Documents/EIT_project/.eitenv/bin/python`.

## Global Constraints

- Venv: `/home/jhonegarcia/Documents/EIT_project/.eitenv/bin/python`; working dir: `/home/jhonegarcia/Documents/EIT_project/src`.
- **No se reentrena nada**: sobre seed 30 se evalúa cada modelo `pipeline/resultados_fase2/modelo_<caso>_M1_seed30.pth`.
- Features/métricas invariantes de `eit_utils` (432 MinMax para A/C, 337 + `StandardScaler` de momentos para B/D col_ini=209; `np.clip(pred,1.0,100.0)`; MAPE_objeto σ_real≥40).
- Malla: `pipeline/malla/elems_mesh.mat` (key `elems`) y `pipeline/malla/nodos_mesh.mat` (key `nodes`); `elems-1` a 0-index.
- Matplotlib backend `Agg` (sin display). Guardar PNG dpi=150 con `bbox_inches='tight'`.
- 6 formas en C/D: `FORMAS` de `eit_utils` (filiforme 0–19999, …, close_pair 100000–119999), `FILAS_POR_FORMA=20000`.
- Output dir: `pipeline/resultados_fase4/` (creado por el script).

---

### Task 1: Script Fase 4 — carga de datos y predicciones para los 4 casos

**Files:**
- Create: `pipeline/run_fase4_viz.py`

**Interfaces:**
- Consumes: `eit_utils` (cargar_y_preparar, split_*, predecir, calcular_metricas, FORMAS, FILAS_POR_FORMA, UMBRAL_OBJETO, N_VOLTAJES_208), `run_fase3_eval` (`preparar_features_test`, `cargar_modelo`, `SEMILLAS`)
- Produces (usará Task 2/3):
  - `cargar_predicciones(semilla)` → `dict {caso: {'gt','pred','errors_abs','mape_elemental','rmse_elemental','bin_gt','bin_pred','cm','idx_test'}}`

- [ ] **Step 1: Crear `pipeline/run_fase4_viz.py`**

```python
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
    return np.nanmean(np.where(gt >= UMBRAL_OBJETO,
                               np.abs(pred - gt) / (gt + 1e-12) * 100, np.nan), axis=0)


def rmse_elemental(gt, pred):
    return np.sqrt(np.mean((pred - gt) ** 2, axis=0))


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
            'rmse_elemental': rmse_elemental(gt, pred),
            'bin_gt': (gt >= UMBRAL_OBJETO).ravel(),
            'bin_pred': (pred >= UMBRAL_OBJETO).ravel(),
            'cm': confusion_matrix((gt >= UMBRAL_OBJETO).ravel(),
                                   (pred >= UMBRAL_OBJETO).ravel()),
            'idx_test': idx_te,
        }
    return out
```

- [ ] **Step 2: Verificar importación y carga de predicciones**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import sys; sys.path.insert(0,'pipeline'); from run_fase3_eval import cargar_modelo, preparar_anger_features_test, SEMILLAS; print('módulo OK')"`
Expected: `módulo OK`

- [ ] **Step 3: Micro-test de `cargar_predicciones` (solo caso A)**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import sys; sys.path.insert(0,'pipeline'); from run_fase4_viz import *; r=cargar_predicciones(SEMILLAS[0]); print('caso_A mape_elem', r['caso_A']['mape_elemental'].shape, 'cm', r['caso_A']['cm'].shape)"`
Expected: `caso_A mape_elem (844,) cm (2,2)`

- [ ] **Step 4: Commit parcial**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/run_fase4_viz.py
git commit -m "feat: Fase 4 viz data loading (M1 predictions seed 30)"
```

---

## Task 2: Figuras 1–3 (scatter, mesh, barras)

**Files:**
- Modify: `pipeline/run_fase4_viz.py`

**Interfaces:**
- Consumes: `cargar_predicciones`, `ETIQ`, `COLORES`, `CASOS`, `DIR_SALIDA`, `DIR_MALLA` (Task 1)
- Produces: `01_scatter_pred_vs_true.png`, `02_mapa_error_mesh.png`, `03_barras_comparativas.png`

- [ ] **Step 1: `grafico_scatter`**

```python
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
        ax.set_title(f"{ETIQ[caso]}  (ρ={np.corrcoef(gt_all, pred_all)[0,1]:.3f})", fontsize=10,)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        plt.colorbar(hb, ax=ax, label='log10(n)', fraction=0.05)
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '01_scatter_pred_vs_true.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")
```

- [ ] **Step 2: `grafico_mesh`**

```python
def grafico_mesh(resultados):
    nodos = sio.loadmat(os.path.join(DIR_MALLA, 'nodos_mesh.mat'))
    elems = sio.loadmat(os.path.join(DIR_MALLA, 'elems_mesh.mat'))['elems'] - 1
    nodos_xy = nodos['nodes']
    triang = tri.Triangulation(nodos_xy[:, 0], nodos_xy[:, 1], elems)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, caso in zip(axes.ravel(), CASOS):
        me = resultados[caso]['mape_elemental']
        tcf = ax.tripcolor(triang, me, shading='flat', cmap='RdYlGn_r', vmin=0, vmax=50)
        ax.triplot(triang, 'k-', lw=0.15, alpha=0.3)
        ax.set_title(f"{ETIQ[caso]}\nMAPE medio = {np.nanmean(me):.1f}%", fontsize=9)
        ax.set_aspect('equal'); ax.axis('off')
        plt.colorbar(tcf, ax=ax, fraction=0.05, label='MAPE (%)')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '02_mapa_error_mesh.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")
```

- [ ] **Step 3: `grafico_barras`** — usa `calcular_metricas` oficial

```python
def calc_metric(r):
    met = calcular_metricas(r['gt'], r['pred'])
    return [met['mape_media'], met['rmse'], met['mae'], met['r2'], met['accuracy'], met['kappa']]


def grafico_barras(resultados):
    metricas = ['MAPE (%)', 'RMSE', 'MAE', 'R²', 'Acc (%)', 'κ']
    vals = {c: calc_metric(resultados[c]) for c in CASOS}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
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
```

- [ ] **Step 4: Verificar sintaxis**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import ast; ast.parse(open('pipeline/run_fase4_viz.py').read()); print('OK sintaxis')"`
Expected: `OK sintaxis`

- [ ] **Step 5: Test de las 3 figuras**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import sys; sys.path.insert(0,'pipeline'); os.makedirs('pipeline/resultados_fase4', exist_ok=True); from run_fase4_viz import *; r=cargar_predicciones(SEMILLAS[0]); grafico_scatter(r); grafico_mesh(r); grafico_barras(r)"`  (añadir `import os` al inicio del -c)
Expected: 3 PNG con los nombres indicados, sin traceback.

- [ ] **Step 6: Commit**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/run_fase4_viz.py
git commit -m "feat: Fase 4 figures 1-3 (scatter, mesh error, comparative bars)"
```

---

## Task 3: Figuras 4–6 (distribución MAPE, matriz de confusión, desglose por forma)

**Files:**
- Modify: `pipeline/run_fase4_viz.py`

**Interfaces:**
- Consumes: `cargar_predicciones`, `FORMAS`, `ETIQ`, `COLORES`, `FILAS_POR_FORMA`, `UMBRAL_OBJETO` (Task 1/2)
- Produces: `04_distribucion_mape.png`, `05_matriz_confusion.png`, `06_desglose_formas.png`

- [ ] **Step 1: `grafico_distribucion`**

```python
def grafico_distribucion(resultados):
    fig, ax = plt.subplots(figsize=(10, 5))
    data, pos = [], []
    for i, c in enumerate(CASOS):
        m = resultados[c]['mape_elemental']
        m = m[~np.isnan(m)]
        data.append(m); pos.append(i)
    bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True, showfliers=False)
    for patch, c in zip(bp['boxes'], CASOS):
        patch.set_facecolor(COLORES[c]); patch.set_alpha(0.7)
    ax.set_xticks(pos)
    ax.set_xticklabels([ETIQ[c] for c in CASOS], fontsize=8)
    ax.set_ylabel('MAPE elemental (%)'); ax.grid(True, alpha=0.3, axis='y')
    ax.set_title('Distribución de MAPE por elemento (844 elementos)')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '04_distribucion_mape.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")
```

- [ ] **Step 2: `grafico_confusion`**

```python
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
```

- [ ] **Step 3: `grafico_desglose_formas`** — barras de MAPE por forma para C y D

```python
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
        ax[col].bar(np.arange(len(FORMAS)), medidas, color=COLORES_S[caso], alpha=0.85)
        ax[col].set_xticks(np.arange(len(FORMAS)))
        ax[col].set_xticklabels(FORMAS, rotation=45, fontsize=8)
        ax[col].set_ylabel('MAPE (%)'); ax[col].set_title(ETIQ[caso])
        ax[col].grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    ruta = os.path.join(DIR_SALIDA, '06_desglose_formas.png')
    plt.savefig(ruta, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  -> {ruta}")
```

- [ ] **Step 4: `main()`** (las 6 figuras)

```python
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
    print(f"\n6 figuras generadas en: {DIR_SALIDA}/")

if __name__ == '__main__':
    main()
```

- [ ] **Step 5: Verificar sintaxis**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import ast; ast.parse(open('pipeline/run_fase4_viz.py').read()); print('OK sintaxis')"`
Expected: `OK sintaxis`

- [ ] **Step 6: Ejecutar completo y verificar salidas**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
mkdir -p pipeline/resultados_fase4
setsid nohup ../.eitenv/bin/python -u pipeline/run_fase4_viz.py > pipeline/resultados_fase4/log_fase4.log 2>&1 < /dev/null &
echo "PID: $!"
sleep 60
ls -la /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase4/
cat /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase4/log_fase4.log
```
Expected: proceso vivo, 6 PNG + `log_fase4.log`, log sin traceback.

- [ ] **Step 7: Commit final**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/run_fase4_viz.py pipeline/resultados_fase4/
git commit -m "feat: Fase 4 visualization results (6 figures)"
```

---

## Self-Review

**Cobertura spec §6:** Task 2 (scatter/mesh/barras ✓), Task 3 (dist/confusión/desglose-formas ✓). Nota: el desglose por forma en C/D se hace **en las figuras** sobre el test de seed 30; los CSVs de MAPE por forma ya existen en Fase 3.
**Placeholder scan:** todas las funciones tienen cuerpo completo; Task 3 Step 3 usa `COLORES` y `FORMAS`. Verificado que los nombres de constantes coinciden con `eit_utils` (`FILAS_POR_FORMA`, `UMBRAL_OBJETO`) y `run_fase3_eval` (`preparar_features_test`, `cargar_modelo`, `SEMILLAS`).
**Type consent:** `cargar_predicciones` devuelve `idx_test` que usa `grafico_desglose_formas`; `calc_metric` consume `dict` de `cargar_predicciones`. Consistente.