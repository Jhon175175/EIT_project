# Resumen Completo del Proyecto EIT Reconstruction

---

## 1. Resumen Ejecutivo

Este proyecto aborda la **reconstrucción de imágenes de conductividad eléctrica (EIT)** mediante **Machine Learning**, comparando el **patrón de inyección Custom** (propio, con momentos estadísticos) frente al estándar **Adjacent+Mono**, bajo un diseño experimental riguroso con **split estratificado por forma** y **métricas normalizadas**.

**Hallazgo principal:** El **patrón Custom supera consistentemente** a Adjacent+Mono en **ambos universos** (original y sintético), con mejora dramática en casos extremos (close_pair: 55× mejora en MAPE).

---

## 2. Objetivos del Proyecto

| Objetivo | Estado |
|----------|--------|
| Comparar patrones de inyección (Adj+Mono vs Custom) | ✅ Completado |
| Desarrollar generador sintético multi-forma (6 formas) | ✅ Completado |
| Implementar patrón Custom con momentos estadísticos | ✅ Completado |
| Diseño experimental balanceado (split por forma) | ✅ Completado |
| Métricas normalizadas (SMAPE, NRMSE) | ✅ Completado |
| Pipeline visualización interactiva | ✅ Completado |
| **Reproducir Paper ANN (Fase 1 nueva)** | 🔄 **En progreso (rama actual)** |
| **Métricas EIT estandarizadas de imagen (Fase 2)** | ⏳ **Pendiente validación** |
| **Paper comparativo académico** | ⏳ Pendiente |

---

## 3. Datasets y Preprocesamiento

### 3.1 Datasets Originales (Paper Base)

| Caso | Patrón | Fuente | Obs | Features | Escalado |
|------|--------|--------|-----|----------|----------|
| **A** | Adjacent+Mono | Original (Paper) | 10,220 | 432 (MinMax/filas) | MinMax por fila |
| **B** | Custom | Original (Paper) | 10,220 | 337 (208V + L2 + 129 mom) | MinMax(208V) + StdScaler(mom) |

### 3.2 Datasets Sintéticos (Generados en este proyecto)

| Caso | Patrón | Fuente | Obs | Formas | Features |
|------|--------|--------|-----|--------|----------|
| **C** | Adjacent+Mono | Sintético | 120,000 | 6 formas × 20k | 432 (MinMax) |
| **D** | Custom | Sintético | 120,001 | 6 formas × 20k | 337 (208V + StdScaler) |

### 3.2.1 Formas Sintéticas (6 formas × 20k = 120k)

| Forma | Índice | Descripción |
|-------|--------|-------------|
| filiforme | 0 | Forma alargada, delgada |
| concave | 1 | Forma cóncava |
| star | 2 | Forma estrella |
| dominant | 3 | Artefacto dominante grande |
| near_boundary | 4 | Cerca del borde |
| close_pair | 5 | Dos objetos cercanos (caso difícil) |

### 3.3 Split Estratificado por Forma (Novedad Metodológica)

| Split | A/B (Original) | **C/D por Forma** | **C/D Total** |
|-------|----------------|-------------------|---------------|
| Train | 7,154 | 7,154 × 6 | **42,924** |
| Val | 1,533 | 1,533 × 6 | **9,198** |
| Test | 1,533 | 1,533 × 6 | **9,198** |

> **Clave:** Cada forma en C/D tiene **exactamente la misma proporción** que A/B total. Split idéntico a paper A/B replicado por forma.

### 3.4 Preprocesamiento y Escalado

| Caso | Voltajes | Momentos | Escalado |
|------|----------|----------|----------|
| **A, C** (Adj+Mono) | 432 (MinMax/filas) | No | MinMax por fila (cada escenario 0-1) |
| **B, D** (Custom) | 208 (ya MinMax) | 129 (1 L2 + 64 par + 64 elec) | **208V ya normalizados** + **StandardScaler solo en 129 momentos** (fit train) |

> **Nota:** Los 208 voltajes en B/D **ya vienen normalizados** (0-1). Solo los 129 momentos (1 L2 + 64 mom_par + 64 mom_elec) reciben StandardScaler (fit en train, transform val/test).

---

## 4. Arquitecturas

### 4.1 Paper ANN (Baseline del Paper Original)
| Hiperparámetro | Valor |
|----------------|-------|
| Hidden layers | 1 |
| Hidden neurons | 369 |
| Activation hidden | ReLU |
| Activation output | Tanh |
| Learning rate | 1.0 |
| Loss | MSE |
| Data scaling | Feature scaling [-1, 1] |
| Cost function | MSE |
| Optimizer | No especificado (SGD implícito) |

> **En Fase 1:** Se entrenará con **mis hiperparámetros de entrenamiento** (optimizer, scheduler, epochs, batch, seed) para comparación justa.

### 4.2 Mi Arquitectura M1 (Custom)
| Componente | Configuración |
|------------|---------------|
| Capa 1 | Linear(512) → ReLU |
| Capa 2 | Linear(1024) → ReLU |
| Capa 3 | Linear(1024) → ReLU |
| Capa 4 | Linear(844) → ReLU (output) |
| **Total params** | ~2.1M |
| **Activación salida** | ReLU (σ ≥ 1 por post-procesado) |

### 4.3 Hiperparámetros de Entrenamiento (Mis Experimentos)
| Hiperparámetro | Valor |
|----------------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-3 (con scheduler) |
| Scheduler | ReduceLROnPlateau / CosineAnnealing |
| Batch size | 32 |
| Epochs | 250 (early stopping) |
| Seed | 30 (fijo) |
| Loss | MSE |
| Post-procesado | `clip(pred, 1.0, 100.0)` |

### 4.4 Gradient Boosting (Baseline Paper)
| Hiperparámetro | Valor (Optimal Paper) |
|----------------|----------------------|
| Estimators | 200 |
| Learning rate | 0.25 (16 el) / 0.1 (32 el) |
| Max features | 0.3 |
| Loss | Least squares / Friedman MSE |

---

## 5. Diseño Experimental

### 5.1 Semillas y Reproducibilidad
- **Seed única: 30** (fija para todo)
- Split paper A/B fijo: train 0-7153, val 7154-8686, test 8687-10219
- Split C/D: estratificado por forma replicando proporciones A/B

### 5.2 Split Paper (Fijo - del Paper Original)
| Split | Índices | Cuenta |
|-------|---------|--------|
| Train | 0 - 7153 | 7,154 |
| Val | 7154 - 8686 | 1,533 |
| Test | 8687 - 10219 | 1,533 |

### 5.3 Split C/D Sintético (Por Forma)
| Forma | Filas | Train | Val | Test |
|-------|-------|-------|-----|------|
| Cada una (6) | 20,000 | 7,154 | 1,533 | 1,533 |
| **Total C/D** | 120k | **42,924** | **9,198** | **9,198** |

---

## 6. Métricas

### 6.1 Métricas del Paper Original
| Métrica | Fórmula | Uso |
|---------|---------|-----|
| **RMSE** | `√mean((pred - real)²)` | Error cuadrático medio |
| **MAE** | `mean(|pred - real|)` | Error absoluto medio |
| **Accuracy** | `% elementos correctos (σ≥40)` | Clasificación binaria |
| **Cohen's κ** | Kappa de Cohen | Concordancia ajustada |

### 6.2 Métricas Normalizadas (Este Proyecto)
| Métrica | Fórmula | Rango | Ventaja |
|---------|---------|-------|---------|
| **SMAPE** | `100 * mean(2|pred-real|/(|pred|+|real|))` | 0-200% | Simétrica, acotada |
| **NRMSE** | `RMSE / (σ_max - σ_min) = RMSE / 99` | 0-1 | Normalizada, comparable cross-domain |

### 6.3 Métricas Normalizadas Calculadas (844 elementos completos, SIN filtro σ≥40)

| Métrica | A (Adj+Mono) | B (Custom) | C (Adj+Mono Sint) | D (Custom Sint) |
|---------|--------------|------------|-------------------|-----------------|
| **MAE** | 5.98 ± 4.80 | 5.43 ± 4.31 | 1.54 ± 0.91 | **0.68 ± 0.66** |
| **MAPE** | 89.5 ± 153.9 | 77.3 ± 123.3 | 20.0 ± 20.1 | **1.33 ± 1.87** |
| **SMAPE** | 15.2 ± 11.5 | 14.1 ± 10.8 | 4.9 ± 2.3 | **1.8 ± 1.7** |
| **RMSE** | 16.17 ± 7.04 | 15.48 ± 6.53 | 7.76 ± 3.15 | **5.29 ± 3.71** |
| **NRMSE** | 0.163 ± 0.071 | 0.156 ± 0.066 | 0.078 ± 0.032 | **0.054 ± 0.038** |

### 6.4 Breakdown por Forma (C vs D - 1,533 test/forma)

| Forma | C MAPE | **D MAPE** | Mejora | C NRMSE | **D NRMSE** |
|-------|--------|------------|--------|---------|-------------|
| filiforme | 15.0% | **0.35%** | 43× | 0.047 | **0.019** |
| concave | 35.1% | **0.58%** | 60× | 0.063 | **0.026** |
| star | 14.6% | **1.24%** | 12× | 0.087 | **0.068** |
| dominant | 9.9% | **3.64%** | 2.7× | 0.116 | **0.107** |
| near_boundary | 6.0% | **1.45%** | 4× | 0.076 | **0.064** |
| **close_pair** | **39.6%** | **0.72%** | **55×** | 0.081 | **0.038** |

> **Hallazgo:** Custom resuelve **close_pair** (caso más difícil) con 55× mejora en MAPE.

---

## 7. Resultados Principales

### 7.1 Comparación Global (Test Set)

| Métrica | **Custom (B/D) GANA** | Adj+Mono (A/C) |
|---------|----------------------|----------------|
| **NRMSE** | **0.054-0.156** | 0.078-0.163 |
| **SMAPE** | **1.8-14.1%** | 4.9-15.2% |
| **MAPE** | **1.3-77.3%** | 20.0-89.5% |
| **MAE** | **0.68-5.43** | 1.54-5.98 |

### 7.2 Conclusiones Clave

1. **Custom supera a Adj+Mono en AMBOS universos** (original y sintético)
2. **Mejora dramática en casos extremos** (close_pair: 55× MAPE)
3. **Métricas normalizadas confirman** superioridad sin sesgo de escala
3. **Split balanceado por forma** elimina sesgo de evaluación
4. **Arquitectura M1 + patrón Custom** = mejor combinación

---

## 8. Visualizaciones Generadas

### 8.1 Fase 4 (4 Figuras)
| Figura | Archivo | Descripción |
|--------|---------|-------------|
| **01_scatter.png** | Scatter σ_real vs σ_pred (2×2) | Hexbin log A/B, scatter C/D |
| **02_barras.png** | Barras agrupadas A vs B \| C vs D | MAPE, SMAPE, RMSE, NRMSE + valores |
| **03_boxplot_nrmse.png** | Boxplots NRMSE 2×2 | Distribución por caso |
| **04_desglose_formas.png** | Desglose C/D por forma | SMAPE + NRMSE con valores |

### 8.2 Fase 5 (Scripts Interactivos)
| Script | Función |
|--------|---------|
| `fase5_visualizar_escenario.py` | 2×2: Scatter + Perfil 1D + **σ REAL malla** + **σ PRED malla** |
| `fase5_percentil_escenarios.py` | Query percentil → tabla TOP_N + .txt índices |

---

## 9. Scripts y Pipeline

### 9.1 Estructura del Pipeline
```
src/
├── pipeline/
│   ├── eit_utils.py              # Helpers: carga, splits, métricas, malla
│   ├── run_fase2_casos.py        # Entrenamiento Fase 2 (1 seed)
│   ├── run_fase3_eval_nueva.py   # Evaluación 8 CSVs
│   ├── run_fase4_viz_nueva.py    # 4 figuras PNG
│   ├── fase5_visualizar_escenario.py  # Visualizador 2×2 + malla
│   ├── fase5_percentil_escenarios.py  # Query percentil
│   ├── paper_ann.py              # [NUEVO] Paper ANN reproducción
│   ├── paper_comparison.py       # [NUEVO] Comparación Paper vs M1
│   ├── imagen_metrics.py         # [NUEVO] Métricas EIT estándar
│   ├── results/
│   │   ├── fase2/                # 4 modelos .pth + indices_splits.txt
│   │   ├── fase3/                # 8 CSVs métricas
│   │   ├── fase4/                # 4 PNGs
│   │   └── fase5/                # PNGs visualizador
│   └── datasets/                 # 4 CSVs (A,B,C,D)
```

### 9.2 Ejecución (desde `/EIT_project`)
```bash
# Fase 2: Entrenamiento
.eitenv/bin/python -u src/pipeline/run_fase2_casos.py

# Fase 3: Evaluación
.eitenv/bin/python -u src/pipeline/run_fase3_eval_nueva.py

# Fase 4: Visualización
.eitenv/bin/python -u src/pipeline/run_fase4_viz_nueva.py

# Fase 5: Visualizador individual
.eitenv/bin/python -u src/pipeline/fase5_visualizar_escenario.py

# Fase 5: Query percentil
.eitenv/bin/python -u src/pipeline/fase5_percentil_escenarios.py

# [NUEVO] Reproducir Paper ANN + Comparación
.eitenv/bin/python -u src/pipeline/paper_ann.py
.eitenv/bin/python -u src/pipeline/paper_comparison.py
```

---

## 10. Entorno y Reproducibilidad

| Componente | Versión |
|------------|---------|
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| NumPy | 2.5.1 |
| Pandas | 3.0.5 |
| Scikit-learn | 1.9.0 |
| Matplotlib | 3.11.1 |
| SciPy | 1.13.1 |
| pdfplumber | 0.11.10 |
| pymupdf | 1.28.2 |

**Venv:** `.eitenv/` en raíz del proyecto
```bash
source .eitenv/bin/activate  # Activar
```

---

## 11. Rama Actual

| Rama | Estado |
|------|--------|
| `main` | Producción estable |
| `origin_synthetic_datasets_comp` | Experimentos sintéticos completados |
| **`new_eit_old_paper_comparison`** | **ACTUAL - Reproducción Paper + Comparación** |

---

## 12. Próximos Pasos (Fase 1 - En Progreso)

### ✅ Completado
- [x] Rama `new_eit_old_paper_comparison` creada
- [x] Documento .md generado
- [x] Pipeline base funcionando (Fases 2-5)

### 🔄 En Progreso (Fase 1)
- [ ] **1.1** Crear `paper_ann.py` con arquitectura exacta (369 hidden, lr=1.0, tanh, MSE, scaling [-1,1])
- [ ] **1.2** Cargar dataset A + split paper fijo + seed=30
- [ ] **1.3** Entrenar **Paper ANN** + **Mi M1** con **MISMOS** hiperparámetros entrenamiento (optimizer, scheduler, epochs, batch, seed=30, mismo split)
- [ ] **1.4** Evaluar ambos: métricas paper + normalizadas
- [ ] **1.5** Visualización completa ambos: scatter, perfil 1D, mallas, barras, boxplots
- [ ] **1.6** Tabla comparativa: Paper Reportado vs Paper Reproducido vs Mi M1

### ⏳ Pendiente (Fase 2 - Pendiente Validación)
- Validar métricas EIT estándar en literatura
- Implementar métricas validadas
- Comparar A,B,C,D con métricas nuevas

### ⏳ Pendiente
- Paper académico comparativo

---

## 13. Referencias

- **Paper Base:** Aller et al., "Study and comparison of different Machine Learning-based approaches to solve the inverse problem in Electrical Impedance Tomographies", *Neural Computing and Applications* (2023) 35:5465–5477, DOI: 10.1007/s00521-022-07988-7
- **Dataset Público:** https://gitlab.citius.usc.es/cograde/datasets_eit_ml_comparative
- **EIDORS:** Forward problem simulation
- **GREIT:** Estándar métricas EIT (referencia para métricas futuras)

---

*Documento generado automáticamente - Proyecto EIT Reconstruction - Rama `new_eit_old_paper_comparison`*