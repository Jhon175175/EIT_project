# EIT Reentrenamiento Fase 2-5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reentrenar modelo M1 (1 seed) con nuevo split estratificado por forma en C/D, regenerar evaluación (Fase 3), visualización (Fase 4) y crear scripts interactivos (Fase 5) con métricas MAE, MAPE, SMAPE, RMSE, NRMSE sobre 844 elementos completos.

**Architecture:** Pipeline existente en `pipeline/` con `eit_utils.py` como núcleo compartido. Fases 2-5 son scripts independientes que cargan modelos/datos y generan artefactos. Nueva Fase 5 añade dos scripts CLI parametrizados.

**Tech Stack:** Python 3.12, PyTorch 2.13, NumPy, Pandas, Matplotlib, Scikit-learn, SciPy. Venv en `.eitenv/`.

## Global Constraints

- Python execution: `../.eitenv/bin/python -u pipeline/<script>` desde `src/`
- M1 architecture: `Linear(512)→ReLU→Linear(1024)→ReLU→Linear(1024)→ReLU→Linear(844)→ReLU` via `construir_arq_m1(input_dim, 844)`
- A/C: 432 features (MinMax por fila), B/D: 337 features (208 v_norm + L2 + 64 mom_par + 64 mom_elec, StandardScaler fit solo train, col_ini=209)
- Target σ: `(s-1)/99` → rango 1-100 S/m
- Split A/B fijo paper: train 0–7153, val 7154–8686, test 8687–10219 (7154/1533/1533)
- Split C/D NUEVO: **por forma** 7154/1533/1533 → total 42924/9198/9198 (6 formas × split A/B)
- Semilla única: 30
- Métricas test: MAE, MAPE, SMAPE, RMSE, NRMSE sobre **844 elementos completos** (sin filtro σ≥40)
- SMAPE = 100·mean(|pred−real|/((|pred|+|real|)/2)), NRMSE = RMSE/99
- Excluir: κ, R², Accuracy, MAPE_objeto (σ≥40), mapas mesh, matrices confusión
- Git: commit por fase, limpiar `__pycache__`, `*.log`, resultados viejos antes de empezar

---

### Task 1: Limpieza total resultados anteriores

**Files:**
- Delete: `pipeline/resultados_fase2/`, `pipeline/resultados_fase3/`, `pipeline/resultados_fase4/`, `pipeline/resultados_metricas_normalizadas/`
- Delete: `pipeline/__pycache__/`, `pipeline/*.log`, `pipeline/resultados_fase*/*.log`

**Interfaces:**
- Consumes: nada
- Produces: workspace limpio para nuevos artefactos

- [ ] **Step 1: Borrar directorios de resultados viejos**
```bash
rm -rf pipeline/resultados_fase2 pipeline/resultados_fase3 pipeline/resultados_fase4 pipeline/resultados_metricas_normalizadas
rm -rf pipeline/__pycache__ pipeline/resultados_fase*/*.log 2>/dev/null; true
```

- [ ] **Step 2: Verificar limpieza**
```bash
ls -la pipeline/ | grep -E "resultados_fase|metricas|__pycache__" || echo "Limpio"
```

- [ ] **Step 3: Commit limpieza**
```bash
git add -A && git commit -m "chore: clean old results Fase 2-5 before re-run"
```

---

### Task 2: Actualizar `eit_utils.py` — nuevo split C/D por forma

**Files:**
- Modify: `pipeline/eit_utils.py:126-140` (función `split_estratificado`)

**Interfaces:**
- Consumes: `n` (filas totales), `seed`, `test_size=0.15`, `val_size=0.15`, `n_geo_por_forma=500`
- Produces: `(idx_train, idx_val, idx_test)` con **exactamente 7154/1533/1533 por forma** (6 formas = 42924/9198/9198 total)

- [ ] **Step 1: Reemplazar `split_estratificado` por versión que replica split A/B por forma**
```python
def split_estratificado(n, seed, test_size=1533/10220, val_size=1533/10220, n_geo_por_forma=500):
    """
    Split estratificado C/D replicando proporciones exactas de A/B por forma.
    A/B: train=7154, val=1533, test=1533 (total 10220).
    C/D: 6 formas → por forma: train=7154, val=1533, test=1533.
    Total C/D: train=42924, val=9198, test=9198.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedShuffleSplit
    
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
```

- [ ] **Step 2: Test rápido del split**
```bash
../.eitenv/bin/python -u -c "
import sys; sys.path.insert(0, 'pipeline')
from eit_utils import split_estratificado
tr, vl, te = split_estratificado(120000, 30)
print(f'Train: {len(tr)}, Val: {len(vl)}, Test: {len(te)}')
print(f'Train/forma: {len(tr)//6}, Val/forma: {len(vl)//6}, Test/forma: {len(te)//6}')
assert len(tr) == 42924 and len(vl) == 9198 and len(te) == 9198
print('OK')
"
```

- [ ] **Step 3: Commit**
```bash
git add pipeline/eit_utils.py && git commit -m "feat: new stratified split C/D matching A/B per-form counts"
```

---

### Task 3: Fase 2 — Reentrenar M1 (1 seed) para A, B, C, D

**Files:**
- Modify: `pipeline/run_fase2_casos.py` (ajustar para 1 seed, usar nuevo split C/D)
- Create: `pipeline/resultados_fase2/` (output: 4 modelos `.pth`, 4 JSON experimento, `indices_splits.txt`)

**Interfaces:**
- Consumes: `eit_utils.cargar_caso_X`, `eit_utils.split_fijo_paper`, `eit_utils.split_estratificado`, `eit_utils.construir_arq_m1`, datasets en `pipeline/datasets/`
- Produces: 
  - `modelo_caso_A_seed30.pth`, `modelo_caso_B_seed30.pth`, `modelo_caso_C_seed30.pth`, `modelo_caso_D_seed30.pth`
  - `experimento_caso_A_M1_seed30.json`, etc. (con loss history, métricas val)
  - `indices_splits.txt` — legible: `caso_A: train=[...], val=[...], test=[...]` etc.

- [ ] **Step 1: Ajustar `run_fase2_casos.py` para 1 seed y nuevo split C/D**
```python
# En run_fase2_casos.py:
SEMILLAS = [30]  # Solo seed 30
# En loop de casos C/D: usar split_estratificado en lugar de split_fijo_paper
# Guardar indices_splits.txt al final
```

- [ ] **Step 2: Ejecutar entrenamiento**
```bash
../.eitenv/bin/python -u pipeline/run_fase2_casos.py
# Tiempo estimado: ~30-40 min (4 casos × 1 seed)
```

- [ ] **Step 3: Verificar modelos generados**
```bash
ls -la pipeline/resultados_fase2/*.pth
cat pipeline/resultados_fase2/indices_splits.txt
```

- [ ] **Step 4: Commit**
```bash
git add pipeline/resultados_fase2/ && git commit -m "feat: Fase 2 reentrenada (1 seed) with new C/D split"
```

---

### Task 4: Fase 3 — Evaluación global, breakdown formas, comparaciones, por escenario

**Files:**
- Create: `pipeline/run_fase3_eval_nueva.py` (nuevo script, no tocar el viejo)
- Output: `pipeline/resultados_fase3/` con:
  - `resumen_global.csv` (4 filas A,B,C,D)
  - `breakdown_formas.csv` (12 filas C/D × 6 formas)
  - `comparacion_patron_adj_mono.csv` (A vs C: global + 6 formas)
  - `comparacion_patron_custom.csv` (B vs D: global + 6 formas)
  - `metricas_escenarios_caso_A.csv`, `_B.csv`, `_C.csv`, `_D.csv` (1 fila por escenario test)

**Interfaces:**
- Consumes: 4 modelos `.pth` de Fase 2, `indices_splits.txt`, `eit_utils` (carga, métricas)
- Produces: 8 CSVs descritos arriba

**Métricas por escenario (844 elementos):**
```python
def metricas_escenario(gt, pred):  # gt, pred shape (844,)
    mae = np.mean(np.abs(pred - gt))
    mape = np.mean(np.abs(pred - gt) / (gt + 1e-12)) * 100
    smape = np.mean(2 * np.abs(pred - gt) / (np.abs(pred) + np.abs(gt) + 1e-12)) * 100
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    nrmse = rmse / 99.0
    return dict(MAE=mae, MAPE=mape, SMAPE=smape, RMSE=rmse, NRMSE=nrmse)
```

**Agregación (media ± std sobre N escenarios):**
```python
def agregar(metricas_lista):  # list of dicts
    df = pd.DataFrame(metricas_lista)
    return {k: (df[k].mean(), df[k].std()) for k in df.columns}
```

- [ ] **Step 1: Crear `run_fase3_eval_nueva.py` con lógica completa**
   - Cargar 4 modelos + splits desde `indices_splits.txt`
   - Para cada caso: inferir sobre test → métricas por escenario → agregar
   - Generar 8 CSVs

- [ ] **Step 2: Ejecutar Fase 3**
```bash
../.eitenv/bin/python -u pipeline/run_fase3_eval_nueva.py
```

- [ ] **Step 3: Verificar CSVs**
```bash
head pipeline/resultados_fase3/resumen_global.csv
head pipeline/resultados_fase3/breakdown_formas.csv
wc -l pipeline/resultados_fase3/metricas_escenarios_caso_C.csv
```

- [ ] **Step 4: Commit**
```bash
git add pipeline/run_fase3_eval_nueva.py pipeline/resultados_fase3/ && git commit -m "feat: Fase 3 nueva evaluación con métricas 844 elementos"
```

---

### Task 5: Fase 4 — Visualización (4 figuras)

**Files:**
- Create: `pipeline/run_fase4_viz_nueva.py`
- Output: `pipeline/resultados_fase4/` con 4 PNGs

**Interfaces:**
- Consumes: modelos, splits, métricas por escenario de Fase 3
- Produces:
  - `01_scatter.png` — 2×2 scatter σ_real vs σ_pred, título: "SMAPE=X.XX, NRMSE=Y.YYY"
  - `02_barras.png` — 1×2 barras (A vs B | C vs D), métricas MAPE/SMAPE/RMSE/NRMSE, **valor encima de cada barra**
  - `03_boxplot_nrmse.png` — 2×2 boxplots NRMSE por escenario (A, B, C, D)
  - `04_desglose_formas.png` — 1×2 (SMAPE | NRMSE), C/D agrupados por forma, **valor encima de cada barra**

**Estilo valores en barras:**
```python
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height + 0.01*max_height,
            f'{height:.2f}', ha='center', va='bottom', fontsize=8)
```

- [ ] **Step 1: Crear `run_fase4_viz_nueva.py`**
   - Fig 1: scatter con título SMAPE/NRMSE global
   - Fig 2: barras con `ax.text` encima de cada barra
   - Fig 3: boxplot 2×2 NRMSE
   - Fig 4: desglose formas 1×2 con valores en barras

- [ ] **Step 2: Ejecutar Fase 4**
```bash
../.eitenv/bin/python -u pipeline/run_fase4_viz_nueva.py
```

- [ ] **Step 3: Verificar PNGs**
```bash
ls -la pipeline/resultados_fase4/*.png
```

- [ ] **Step 4: Commit**
```bash
git add pipeline/run_fase4_viz_nueva.py pipeline/resultados_fase4/ && git commit -m "feat: Fase 4 nueva visualización (4 figuras)"
```

---

### Task 6: Fase 5 — Scripts interactivos (visualizador + percentil query)

**Files:**
- Create: `pipeline/fase5_visualizar_escenario.py`
- Create: `pipeline/fase5_percentil_escenarios.py`
- Create: `pipeline/resultados_fase5/` (opcional, para PNGs guardados)

**Interfaces:**
- Consumes: modelos `.pth`, `scaler_*.pkl` (B/D), `indices_splits.txt`, datasets
- `fase5_visualizar_escenario.py` params:
  ```python
  CASO = 'C'; SPLIT = 'test'; IDX_ESCENARIO = 87654; GUARDAR_PNG = True
  ```
- `fase5_percentil_escenarios.py` params:
  ```python
  CASO = 'C'; METRICA = 'SMAPE'; PERCENTIL = 10; SPLIT = 'test'
  TOP_N = 20; ORDENAR = 'desc'; GUARDAR_TABLA = True
  ```

**Lógica visualizador:**
1. Leer `indices_splits.txt` → obtener lista índices del split
2. Validar que `IDX_ESCENARIO` esté en ese split (o buscar en todos si `SPLIT='auto'`)
3. Cargar modelo + escalador → inferir ese índice
4. Calcular 5 métricas (844 elementos)
5. Graficar: subplot 1 scatter real vs pred, subplot 2 perfil 1D (líneas)
6. Título con 5 métricas → `plt.show()` + guardar PNG

**Lógica percentil:**
1. Cargar modelo + escalador
2. Inferir sobre **todos los índices** del split indicado (o train+val+test si `all`)
3. Calcular métrica pedida por escenario
4. Calcular percentil (p10 = percentil 10, etc.)
5. Filtrar índices en ese percentil → ordenar `ORDENAR` (desc = mayor error primero)
6. Imprimir tabla `TOP_N` filas en consola
7. Si `GUARDAR_TABLA`: guardar lista índices en `.txt`

- [ ] **Step 1: Crear `fase5_visualizar_escenario.py`**
- [ ] **Step 2: Crear `fase5_percentil_escenarios.py`**
- [ ] **Step 3: Test visualizador con un índice conocido**
```bash
../.eitenv/bin/python -u pipeline/fase5_visualizar_escenario.py
# Debe abrir ventana matplotlib con scatter + perfil
```

- [ ] **Step 4: Test percentil query**
```bash
../.eitenv/bin/python -u pipeline/fase5_percentil_escenarios.py
# Debe imprimir tabla en consola
```

- [ ] **Step 5: Commit**
```bash
git add pipeline/fase5_*.py pipeline/resultados_fase5/ && git commit -m "feat: Fase 5 scripts interactivos (visualizador + percentil query)"
```

---

### Task 7: Actualizar documentación y resumen

**Files:**
- Modify: `docs/resumen_proyecto_EIT.txt` (actualizar con nuevas fases, métricas, splits)
- Create: `docs/superpowers/specs/2026-08-11-eit-reentrenamiento-fase2-5-design.md` (este plan como spec)

**Interfaces:**
- Consumes: resultados de todas las fases
- Produces: docs actualizados

- [ ] **Step 1: Actualizar `resumen_proyecto_EIT.txt`** con:
   - Nuevo split C/D (42924/9198/9198)
   - Métricas 844 elementos (sin σ≥40)
   - 4 figuras Fase 4
   - 2 scripts Fase 5

- [ ] **Step 2: Commit docs**
```bash
git add docs/ && git commit -m "docs: update project summary and spec for re-run Fase 2-5"
```

---

### Task 8: Verificación end-to-end y commit final

**Files:** todos los anteriores

- [ ] **Step 1: Ejecutar pipeline completo de prueba (rápido, solo Fase 3-5 ya que Fase 2 tarda)**
   - Verificar que Fase 3 lee modelos de Fase 2
   - Verificar que Fase 4 lee métricas de Fase 3
   - Verificar que Fase 5 lee modelos de Fase 2 + splits

- [ ] **Step 2: Test rápido Fase 5 con índice del percentil**
```bash
# Editar fase5_percentil_escenarios.py: CASO='C', METRICA='NRMSE', PERCENTIL=10
../.eitenv/bin/python -u pipeline/fase5_percentil_escenarios.py
# Copiar un índice → pegar en fase5_visualizar_escenario.py → correr
```

- [ ] **Step 3: Commit final**
```bash
git add -A && git commit -m "feat: complete re-run Fase 2-5 with new split, metrics, viz, and interactive scripts"
```

---

## Spec Coverage Checklist

| Requirement | Task |
|-------------|------|
| Limpieza total resultados viejos | Task 1 |
| Split C/D por forma = A/B (7154/1533/1533 × 6) | Task 2 |
| Reentrenar M1 1 seed (A,B,C,D) | Task 3 |
| Fase 3: resumen global 4 filas (MAE, MAPE±std, SMAPE±std, RMSE±std, NRMSE±std) | Task 4 |
| Fase 3: breakdown formas C/D 12 filas (mismas métricas) | Task 4 |
| Fase 3: comparacion_patron_adj_mono.csv (A vs C global+formas) | Task 4 |
| Fase 3: comparacion_patron_custom.csv (B vs D global+formas) | Task 4 |
| Fase 3: 4 CSVs por escenario test (1533/1533/9198/9198 filas) | Task 4 |
| Excluir κ, R², Acc, MAPE_objeto | Task 4 |
| Fase 4: scatter con SMAPE/NRMSE en título | Task 5 |
| Fase 4: barras MAPE/SMAPE/RMSE/NRMSE con valores encima | Task 5 |
| Fase 4: boxplot NRMSE 2×2 (A,B,C,D) | Task 5 |
| Fase 4: desglose formas C/D (SMAPE|NRMSE) con valores encima | Task 5 |
| Eliminar mesh, confusión, desglose MAPE viejo | Task 5 |
| Fase 5: visualizador (CASO, SPLIT, IDX → scatter+perfil+métricas) | Task 6 |
| Fase 5: percentil query (CASO, METRICA, PERCENTIL, SPLIT → tabla ordenada) | Task 6 |
| Fase 5: flag GUARDAR_TABLA → .txt con índices | Task 6 |
| indices_splits.txt generado en Fase 2 | Task 3 |

---

## Type Consistency Check

- `split_estratificado` signature unchanged (returns 3 arrays) ✓
- `metricas_escenario` returns dict with 5 keys ✓
- `agregar` returns dict of (mean, std) tuples ✓
- All CSV columns match across tasks ✓
- Script params use exact names from design ✓

---

**Plan complete and saved to `docs/superpowers/plans/2026-08-11-eit-reentrenamiento-fase2-5-design.md`. Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**