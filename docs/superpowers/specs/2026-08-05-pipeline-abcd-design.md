# Spec — Pipeline ABCD de reconstrucción EIT (Fases 1–4)

**Fecha:** 2026-08-05
**Estado:** Aprobada por el usuario
**Objetivo:** Recrear el pipeline Python de experimentación sobre los 4 datasets (A/B/C/D)
que se perdió (no estaba en git), comparando patrón Adjacent+Mono vs patrón Custom en
escenarios originales (A/B) y escenarios extremos multi-forma (C/D), con la misma
arquitectura en todos los casos.

---

## 1. Contexto y línea base

- Los 4 datasets están validados y son línea base inmutable (`pipeline/datasets/`).
- A y B comparten los mismos 10,220 vectores σ (paper, verificado con `diff`).
- C y D comparten los mismos 120,000 vectores σ (sintético, **regenerado** el 2026-08-05
  tras el fix del Caso D; verificado con `np.array_equal`).
- Estructura de archivos:

| Caso | Archivo | Filas | Cols | Header | Features |
|------|---------|-------|------|--------|----------|
| A | `caso_A_original_adj_mono.csv` | 10,220 | 1,276 | No | 432V norm |
| B | `caso_B_original_custom.csv` | 10,220 | 1,052 | No | 337 feat |
| C | `caso_C_sintetico_adj_mono.csv` | 120,000 | 1,276 | No | 432V norm |
| D | `caso_D_sintetico_custom.csv` | 120,001 | 1,052 | **Sí** | 337 feat |

- Las 6 formas en C/D ocupan filas contiguas (20k por forma):
  filiforme 0–19999, concave 20000–39999, star 40000–59999, dominant 60000–79999,
  near_boundary 80000–99999, close_pair 100000–119999.

### Reglas críticas (heredadas de `RESUMEN.md`)
1. `d*.csv` / casos sin header → `pd.read_csv(..., sep=';', header=None)`. Caso D → `header=0`.
2. **Nunca usar NormaL2 precalculada**; recalcular con `np.linalg.norm(volt, axis=1)`.
3. Features A/C = MinMax por fila de 432V; B/D = 337 (208 v_norm + L2 + 64 mom_par + 64 mom_elec).
4. Target σ: escalar `(s-1)/99` → [0,1]; salida **ReLU** + `np.clip(pred, 1.0, 100.0)`.
5. MAPE_objeto: solo σ_real ≥ 40, excluir NaN. Accuracy/κ: binarizar umbral 40.
6. Splits: A/B fijo paper (train 0–7153, val 7154–8686, test 8687–10219);
   C/D estratificado por geometría (500×40), 70/15/15.
7. Semillas: [30, 150, 600], reportar media±std.

---

## 2. Arquitecturas (todas con activación ReLU en capas y salida)

| # | Capas ocultas | Dropout | Act. salida |
|---|---------------|---------|-------------|
| M1 | Linear(512)→ReLU → Linear(1024)→ReLU → Linear(1024)→ReLU → Linear(844) | No | ReLU |
| M2 | Linear(1024)→ReLU → Linear(2048)→ReLU → Linear(2048)→ReLU → Linear(844) | No | ReLU |
| M3 | Linear(512)→ReLU→Drop(.2) → Linear(1024)→ReLU→Drop(.2) → Linear(1024)→ReLU→Drop(.2) → Linear(1024)→ReLU→Drop(.2) → Linear(844) | Sí (0.2) | ReLU |

- Input dim: 432 (A/C) o 337 (B/D) — la primera capa se ajusta al input.
- Post-predicción: `np.clip(pred, 1.0, 100.0)` tras `unscale_sigma`.

### Parámetros de entrenamiento comunes
- Batch 32, épocas 250, optim AdamW, LR inicial 1e-3, WD 1e-4.
- Scheduler: ReduceLROnPlateau(patience=10, factor=0.1, min_lr=1e-6).
- Loss: MSELoss sobre σ normalizada [0,1].
- Semillas: [30, 150, 600].

---

## 3. Fase 1 — Selección de arquitectura (script `run_fase1_arq.py`)

**Solo se ejecuta sobre Caso A** (10,220 filas, 432V, sin header).

### Fase 1a — Búsqueda
- 3 arquitecturas (M1, M2, M3) × 3 semillas = **9 entrenamientos**.
- Split fijo del paper: train 0–7153, val 7154–8686, test 8687–10219.
- Features: 432V → MinMax por fila.
- **Criterio de selección**: MAPE_objeto de **VALIDACIÓN** (no test, evita data peeking).
- Salidas (`resultados_fase1/`):
  - `experimento_M<X>_seed<s>.json` por entrenamiento (mejor val MSE, época, métricas test).
  - `resumen_arquitecturas.csv` con val MAPE_objeto promedio (media±std) por arquitectura.
- La decisión de `M_opt` la toma el usuario a partir de `resumen_arquitecturas.csv`.

### Fase 1b — Sanity-check en C (tras elegir M_opt)
- Entrenar M_opt sobre un **subconjunto de C** (1 forma = 20k filas) por ~30 épocas.
- Verificar: pérdida de validación decreciente y val MAPE_objeto razonable (no patológico).
- Si colapsa → revisar arquitectura ANTES de Fase 2.
- Salida: `resultados_fase1/sanity_check_C.json`.

### Regla de control
**Fase 2 NO se lanza hasta que el usuario apruebe tras ver `resumen_arquitecturas.csv`
y el sanity-check.**

---

## 4. Fase 2 — Entrenar A/B/C/D con M_opt (script `run_fase2_casos.py`)

- 4 casos × 3 semillas = **12 entrenamientos** con la arquitectura M_opt elegida.
- Mismo split y parámetros que Fase 1.
- Features: A/C = 432V norm; B/D = 337 feat (momentos con StandardScaler fit solo en train).
- Salidas (`resultados_fase2/`):
  - `modelo_<caso>_<M_opt>_seed<s>.pth`
  - `experimento_<caso>_seed<s>.json` (métricas test: RMSE, MAE, MAPE_objeto, Accuracy, κ)
  - `resumen_casos.csv` con media±std por caso.

---

## 5. Fase 3 — Evaluación general y desglose por forma (script `run_fase3_eval.py`)

- **A/B**: evaluación general sobre test fijo del paper.
- **C/D**: evaluación general (test estratificado) **+ desglose por forma**:
  - Sin reentrenar: se evalúa el modelo combinado de C (o D) sobre las filas test de
    cada una de las 6 formas (slicing por rangos de filas).
- Métricas: RMSE, MAE, MAPE_objeto, Accuracy, Cohen's κ (mismas fórmulas de `RESUMEN.md` §5).
- Salidas (`resultados_fase3/`):
  - `evaluacion_general.csv`
  - `desglose_formas.csv` (MAPE_objeto por forma y patrón)
  - tablas de comparación: A↔C (mismo patrón, distinta fuente), B↔D (idem),
    A↔B (patrón distinto, misma fuente), C↔D (idem).

---

## 6. Fase 4 — Visualización (script `run_fase4_viz.py`)

Reutiliza la lógica de `viz_resultados.py` (adaptada a rutas nuevas):
- Scatter σ_real vs σ_pred por caso.
- Mapa de error MAPE en la malla FEM.
- Barras comparativas A vs B, C vs D.
- Distribución MAPE elemental (boxplot).
- Matriz de confusión (Fondo/Objeto).
- Para C/D: desglose por forma de MAPE (barras/boxplot).
- Salidas en `resultados_fase4/`.

---

## 7. Estructura de scripts y directorios

```
pipeline/
├── datasets/                    # A/B/C/D (ya validados)
├── malla/                       # elems_mesh.mat, nodos_mesh.mat
├── run_fase1_arq.py             # Búsqueda M1-M3 sobre A + sanity-check en C
├── run_fase2_casos.py           # Entrenar A/B/C/D con M_opt (3 seeds)
├── run_fase3_eval.py            # Evaluación general + desglose por forma
├── run_fase4_viz.py             # Visualización
├── resultados_fase1/
├── resultados_fase2/
├── resultados_fase3/
└── resultados_fase4/
```

- Los 3 primeros scripts son independientes y corren en orden (1 → 2 → 3 → 4).
- Fase 2 depende de la decisión del usuario tras Fase 1.

---

## 8. Métricas y fórmulas (invariantes)

| Métrica | Fórmula | Dominio |
|---------|---------|---------|
| RMSE | √(mean((σ_pred−σ_real)²)) | 844 elementos |
| MAE | mean(\|σ_pred−σ_real\|) | 844 |
| MAPE_objeto | mean(\|σ_pred−σ_real\|/σ_real)·100, solo σ_real ≥ 40 | solo objeto |
| Accuracy | (TP+TN)/total, umbral σ≥40 | 844 binarizados |
| Cohen's κ | (p_o−p_e)/(1−p_e), umbral σ≥40 | 844 binarizados |

Interpretación (de `RESUMEN.md` §5): MAPE bajo + RMSE alto = falsos positivos alrededor;
RMSE >> MAE = errores catastróficos localizados (outliers).

---

## 9. Fuera de alcance (por ahora)

- V5 (entrenamiento por forma individual) — se decide después.
- Evaluación cruzada 4×4 (modelo entrenado en X evaluado en Y) — se decide después.
- GPU / aceleración.
