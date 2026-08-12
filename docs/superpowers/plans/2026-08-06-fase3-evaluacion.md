# Fase 3 — Evaluación General y Desglose por Forma (script `run_fase3_eval.py`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear y ejecutar `pipeline/run_fase3_eval.py` que, sin reentrenar, evalúa los 12 modelos M1 ya entrenados en Fase 2 (A/B/C/D × 3 semillas) sobre sus respectivos tests, produce `evaluacion_general.csv`, `desglose_formas.csv` (MAPE_objeto por forma en C/D) y las 4 tablas de comparación A↔C, B↔D, A↔B, C↔D.

**Architecture:** Un script independiente que reutiliza `eit_utils` para carga/features/métricas. Para cada (caso, semilla) reproduce el split exacto de Fase 2 (fijo del paper para A/B; `split_estratificado` para C/D), recalcula el `StandardScaler` de momentos desde las filas de train (no se guardó en Fase 2, pero es determinista), carga el `.pth` y computa métricas sobre el test. Para C/D además agrupa las filas de test por forma (row//20000) y calcula métricas por forma. Finalmente arma las comparaciones.

**Tech Stack:** Python 3.12, PyTorch 2.13.0+cu130, scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.1. Venv: `/home/jhonegarcia/Documents/EIT_project/.eitenv/bin/python`.

## Global Constraints

- Venv: `/home/jhonegarcia/Documents/EIT_project/.eitenv/bin/python`; working dir: `/home/jhonegarcia/Documents/EIT_project/src`.
- **No se reentrena nada**: solo se cargan `pipeline/resultados_fase2/modelo_<caso>_M1_seed<s>.pth`.
- **Nunca usar NormaL2 precalculada**; recalcular con `np.linalg.norm`.
- Features: A/C = MinMax por fila de 432V; B/D = 337 (208 v_norm + L2 + 64 mom_par + 64 mom_elec), momentos escalados con `StandardScaler` **fit solo en train** (col_ini=209).
- Split A/B: fijo paper (train 0–7153, val 7154–8686, test 8687–10219). Split C/D: `split_estratificado(n, semilla)` (test_size 0.15, val_size 0.15).
- Salida de red: `np.clip(unscale_sigma(pred), 1.0, 100.0)`.
- Métricas: RMSE, MAE, MAPE_objeto (solo σ_real≥40, excluir NaN), Accuracy y Cohen's κ (umbral 40) — fórmulas invariantes de `eit_utils.calcular_metricas`.
- Semillas: `[30, 150, 600]`, reportar media±std.
- 6 formas en C/D (filas contiguas de 20k): filiforme 0–19999, concave 20000–39999, star 40000–59999, dominant 60000–79999, near_boundary 80000–99999, close_pair 100000–119999.
- Output dir: `pipeline/resultados_fase3/` (creado por el script).
- **Verificación obligatoria**: las métricas generales de Fase 3 sobre C/D deben reproducir las de `resultados_fase2/experimento_*.json` (mismas features + mismo split). Si difieren → bug de repro. Para A/B, las features son deterministas sin scaler, así que deben coincidir con los JSON.

---

### Task 1: Añadir `construir_arq_m1` a `eit_utils.py` y crear `run_fase3_eval.py` (carga + evaluación general)

**Files:**
- Modify: `pipeline/eit_utils.py` (añadir arquitectura M1 compartida)
- Create: `pipeline/run_fase3_eval.py`

**Interfaces:**
- Consumes: `eit_utils` (carga, features, splits, métricas), `pipeline/resultados_fase2/modelo_<caso>_M1_seed<s>.pth` y `experimento_<caso>_M1_seed<s>.json`.
- Produces:
  - `eit_utils.construir_arq_m1(input_dim, output_dim=844)` → `nn.Sequential` M1
  - `run_fase3_eval.evaluar_caso(caso, semilla, idx_train, idx_test)` → `(dict_metricas, idx_test, pred_test)`

- [ ] **Step 1: Añadir arquitectura M1 a `eit_utils.py`**

Añadir al final del módulo (sin tocar lo existente):

```python
# ---------- Arquitectura M_opt (M1) ----------
def construir_arq_m1(input_dim, output_dim=844):
    return nn.Sequential(
        nn.Linear(input_dim, 512), nn.ReLU(),
        nn.Linear(512, 1024), nn.ReLU(),
        nn.Linear(1024, 1024), nn.ReLU(),
        nn.Linear(1024, output_dim), nn.ReLU(),
    )
```

- [ ] **Step 2: Verificar que `eit_utils` sigue importando**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import sys; sys.path.insert(0,'pipeline'); import eit_utils; m=eit_utils.construir_arq_m1(432); print('OK', sum(p.numel() for p in m.parameters()))"`
Expected: `OK` con el número de parámetros (sin error).

- [ ] **Step 3: Crear `pipeline/run_fase3_eval.py` — parte carga y evaluación general**

```python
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
```

- [ ] **Step 4: Verificar sintaxis**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import ast; ast.parse(open('pipeline/run_fase3_eval.py').read()); print('OK sintaxis')"`
Expected: `OK sintaxis`

- [ ] **Step 5: Commit parcial**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/eit_utils.py pipeline/run_fase3_eval.py
git commit -m "feat: add Fase 3 evaluation loader (M1 eval without retraining)"
```

---

### Task 2: `main()` de Fase 3 — evaluación general, desglose por forma y comparaciones

**Files:**
- Modify: `pipeline/run_fase3_eval.py` (añadir `main()`)

**Interfaces:**
- Consumes: `evaluar_caso`, `obtener_splits`, `FORMAS` (Task 1)
- Produces: `pipeline/resultados_fase3/` → `evaluacion_general.csv`, `desglose_formas.csv`, `comparaciones.csv`, `log_fase3.log` (por terminal)

- [ ] **Step 1: Añadir `main()`**

```python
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
```

- [ ] **Step 2: Verificar sintaxis**

Run: `cd /home/jhonegarcia/Documents/EIT_project/src && ../.eitenv/bin/python -c "import ast; ast.parse(open('pipeline/run_fase3_eval.py').read()); print('OK sintaxis')"`
Expected: `OK sintaxis`

- [ ] **Step 3: Commit parcial**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/run_fase3_eval.py
git commit -m "feat: add Fase 3 evaluation, per-form breakdown and comparisons"
```

---

### Task 3: Ejecutar Fase 3 y verificar reproducción contra Fase 2

**Files:**
- Run: `pipeline/run_fase3_eval.py`
- Verify: `pipeline/resultados_fase3/verificacion_vs_fase2.csv`

**Interfaces:**
- Consumes: Task 2 `main()`
- Produces: 5 CSV en `pipeline/resultados_fase3/`

- [ ] **Step 1: Ejecutar en background**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
mkdir -p pipeline/resultados_fase3
setsid nohup ../.eitenv/bin/python -u pipeline/run_fase3_eval.py > pipeline/resultados_fase3/log_fase3.log 2>&1 < /dev/null &
echo "PID: $!"
```

- [ ] **Step 2: Verificar arranque y progreso**

```bash
sleep 20
cat /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase3/log_fase3.log
ps aux | grep run_fase3_eval | grep -v grep
```
Expected: proceso vivo, log muestra los 4 casos sin traceback (la carga de los 4 datasets tarda ~1-2 min; C/D pesan).

- [ ] **Step 3: Verificar reproducción vs Fase 2 (CRÍTICO)**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
column -s, -t pipeline/resultados_fase3/verificacion_vs_fase2.csv
```
Expected: `diff_mape` ≤ 0.5 y `diff_rmse` ≤ 0.1 para las 12 filas (features+split reproducidos exactamente). Si alguna fila excede → el scaler de momentos o el split no se reprodujo: detener y debuggear antes de presentar resultados.

- [ ] **Step 4: Confirmar salidas finales**

```bash
ls -la /home/jhonegarcia/Documents/EIT_project/src/pipeline/resultados_fase3/
```
Expected: `evaluacion_general.csv`, `desglose_formas.csv`, `desglose_formas_resumen.csv`, `comparaciones.csv`, `verificacion_vs_fase2.csv`, `log_fase3.log`. Proceso terminado.

- [ ] **Step 5: Commit final de resultados**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
git add pipeline/resultados_fase3/ pipeline/run_fase3_eval.py pipeline/eit_utils.py
git commit -m "feat: Fase 3 results (evaluation, per-form breakdown, comparisons)"
```

---

### Task 4: Presentar resultados al humano y DETENERSE para Fase 4

**Files:**
- Read: `pipeline/resultados_fase3/desglose_formas_resumen.csv`, `comparaciones.csv`, `evaluacion_general.csv`

- [ ] **Step 1: Leer tablas de resultados**

```bash
cd /home/jhonegarcia/Documents/EIT_project/src
column -s, -t pipeline/resultados_fase3/desglose_formas_resumen.csv
column -s, -t pipeline/resultados_fase3/comparaciones.csv
```

- [ ] **Step 2: Presentar al humano**
  - Tabla `evaluacion_general` (media±std por caso).
  - Tabla `desglose_formas_resumen` (MAPE_objeto por forma en C/D).
  - Tabla `comparaciones` (A↔C, B↔D, A↔B, C↔D).
  - Mención de la verificación vs Fase 2 (reproducción OK).
- [ ] **Step 3: DETENER.** NO iniciar Fase 4 (visualización) hasta aprobación humana.
