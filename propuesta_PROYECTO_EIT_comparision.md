# Plan de Ejecución: Reproducción Paper ANN + Comparación con M1 + Métricas EIT Estándar

**Fecha:** 10 de septiembre de 2026  
**Rama:** `new_eit_old_paper_comparison`  
**Estado:** Pre-experimentación (definición de protocolos)

---

## 1. Escenarios de Comparación ANN Paper vs M1

Para garantizar una comparación justa y publicable, se definen **dos escenarios experimentales** con propósitos distintos:

### Escenario A: Reproducción Fiel del Paper Original

**Objetivo:** Validar que podemos reproducir los resultados reportados en Aller et al. (2023) usando su configuración exacta. Esto es crucial para establecer credibilidad metodológica antes de comparar con M1. [1][6]

| Componente | Configuración Exacta (Paper) | Justificación |
|------------|------------------------------|---------------|
| **Dataset** | A (Adjacent+Mono, 10,220 obs) | Dataset original del paper |
| **Split** | Train: 0-7153, Val: 7154-8686, Test: 8687-10219 | Split fijo del paper [1] |
| **Feature Scaling** | **Global MinMax [-1, 1]** (fit en train, transform val/test) | El paper especifica "feature scaling [-1, 1]" [1] |
| **Arquitectura** | 1 hidden layer, 369 neuronas, ReLU hidden, Tanh output | Arquitectura exacta reportada [1][6] |
| **Learning Rate** | 1.0 | Valor explícito en el paper [1] |
| **Loss** | MSE | Especificado en el paper [1] |
| **Optimizer** | **SGD con momentum=0.9** (asunción) | El paper no lo especifica, pero por lr=1.0 y época (2023), SGD clásico es lo más probable. Adam con lr=1.0 divergería. |
| **Scheduler** | Ninguno | No mencionado en el paper [1] |
| **Epochs** | No especificado (asumir 100-200 o hasta convergencia) | El paper no reporta número de epochs [1] |
| **Batch Size** | No especificado (asumir 32-64, típico en 2023) | No reportado en el paper [1] |
| **Seed** | 30 (fija) | Para reproducibilidad interna |

**Asumpciones críticas (por falta de información en el paper):**

1. **Optimizer:** SGD con momentum=0.9. Justificación: lr=1.0 es incompatible con Adam/AdamW (típicamente 1e-3 a 1e-4). SGD con lr alto es común en redes poco profundas. [18][21]
2. **Epochs:** 150 con early stopping (paciencia=10). Justificación: valor razonable para red pequeña sin sobreajuste.
3. **Batch Size:** 64. Justificación: balance entre velocidad y estabilidad para 10k muestras.

**Métrica de éxito:** Si los resultados (RMSE, MAE, Accuracy σ≥40, Cohen's κ) están dentro del ±10% de los reportados en el paper, se considera reproducción exitosa. [1]

---

### Escenario B: Comparación Justa de Arquitecturas (Paper ANN vs M1)

**Objetivo:** Aislar el efecto de la arquitectura (ANN vs M1) eliminando diferencias en hiperparámetros de entrenamiento. Ambos modelos se entrenan **exactamente igual**, solo cambia la arquitectura.

| Componente | Configuración Común (ANN y M1) | Justificación |
|------------|--------------------------------|---------------|
| **Dataset** | A (Adjacent+Mono) y B (Custom) por separado | Para comparar arquitecturas en cada patrón |
| **Split** | Mismo split fijo del paper (train 0-7153, etc.) | Consistencia con Escenario A |
| **Feature Scaling** | **StandardScaler** (fit train, transform val/test) | Escalado moderno compatible con AdamW. Ambos modelos reciben los mismos datos preprocessados. |
| **Optimizer** | AdamW (weight_decay=1e-5) | Optimizer estándar en DL moderno, estable con lr=1e-3 [18][21] |
| **Learning Rate** | 1e-3 con ReduceLROnPlateau (factor=0.5, paciencia=10) | Scheduler robusto que evita estancamiento |
| **Loss** | MSE | Consistencia con paper y práctica estándar |
| **Batch Size** | 32 | Balance memoria/velocidad para M1 (2.1M params) |
| **Epochs** | 250 con early stopping (paciencia=20) | Suficiente para convergencia de M1 sin sobreajuste |
| **Seed** | 30 (fija para todo: split, init, DataLoader) | Reproducibilidad total |
| **Activación Output** | **ReLU** (ambos) + post-procesado `clip(pred, 1.0, 100.0)` | σ ∈ [1, 100] por construcción del dataset |

**Diferencia clave:** 
- **Paper ANN:** 1 hidden layer, 369 neuronas, ReLU→Tanh (modificado a ReLU→ReLU para consistencia con M1).
- **M1:** 4 capas (512→1024→1024→844), todas ReLU.

**Métricas de evaluación:**
- **Métricas pixel-a-pixel:** RMSE, MAE, SMAPE, NRMSE (ya implementadas).
- **Métricas de imagen EIT:** PE, RES, SD, RNG, AR (ver Sección 2).
- **Métricas de similitud estructural:** SSIM, PSNR, ICC (ver Sección 2).

**Hipótesis a validar:**
1. M1 superará a Paper ANN en todas las métricas por mayor capacidad representacional.
2. La diferencia será mayor en casos complejos (close_pair, near_boundary).
3. Custom (B) mejorará ambos modelos vs Adjacent+Mono (A).

---

## 2. Métricas EIT Estándar para Publicación

Actualmente tu proyecto usa métricas **pixel-a-pixel** (MAE, MAPE, SMAPE, RMSE, NRMSE), que son necesarias pero **insuficientes** para publicación en EIT. La literatura exige métricas que evalúen **geometría, contraste y calidad de imagen**. [9][10][17][18][20][25][27][34][36][37][39]

### 2.1 Métricas GREIT (Consenso en EIT)

Estas 5 métricas fueron definidas por el consorcio GREIT (Graz consensus Reconstruction algorithm for EIT) y son **el estándar de facto** en papers de EIT desde 2009. [17][19][20][23][24][28][29][30][31][35][40]

| Métrica | Nombre | Qué mide | Fórmula (simplificada) | Ideal |
|---------|--------|----------|------------------------|-------|
| **AR** | Amplitude Response | Si la conductividad predicha tiene la magnitud correcta (contraste) | `AR = Σ(σ_pred) / Σ(σ_real)` en región de interés | 1.0 |
| **PE** | Position Error | Error en la ubicación del objeto (centroide) | `PE = ‖c_pred - c_real‖ / R` (R = radio del dominio) | 0.0 |
| **RES** | Resolution | Tamaño relativo del objeto reconstruido | `RES = √(A_pred / A_real)` (A = área en píxeles > umbral) | 1.0 |
| **SD** | Shape Deformation | Cuánto se deforma la forma respecto a un círculo/elipse | `SD = 1 - (A_pred ∩ A_círculo) / A_pred` | 0.0 |
| **RNG** | Ringing | Artefactos de signo opuesto alrededor del objeto | `RNG = Σ(σ_pred < 0 fuera del objeto) / Σ(σ_pred > 0 dentro)` | 0.0 |

**Referencias clave:**
- Adler et al. (2009): "GREIT: a unified approach to 2D linear EIT reconstruction of lung images" [17][20][30]
- Grychtol et al. (2016): "3D EIT image reconstruction with GREIT" [19][29]
- EIDORS tutorial: Implementación oficial en MATLAB/Python [23][32][33][35]

**Implementación práctica:**
1. **Binarizar** σ_pred y σ_real con umbral (ej. σ > 40 para objetos, background=1).
2. **Calcular centroide** (c_pred, c_real) como promedio ponderado por σ.
3. **Calcular área** (A_pred, A_real) como conteo de píxeles > umbral.
4. **Calcular círculo equivalente** con misma área que A_pred para SD.
5. **RNG** requiere identificar píxeles negativos fuera de la región del objeto.

**Nota:** Estas métricas asumen **objetos individuales**. Para multi-objeto (tus 6 formas), calcular por objeto y promediar, o reportar rango.

---

### 2.2 Métricas de Similitud Estructural (Visión Computacional)

Estas métricas son comunes en papers recientes de deep learning para EIT (2020-2025) y evalúan **calidad perceptual de imagen**, no solo error numérico. [16][18][25][27][34][36][37][38][39]

| Métrica | Nombre | Qué mide | Rango | Ideal |
|---------|--------|----------|-------|-------|
| **SSIM** | Structural Similarity Index | Similitud estructural (luminancia, contraste, estructura) | 0-1 | 1.0 |
| **MSSIM** | Mean SSIM | SSIM promedio en ventanas deslizantes | 0-1 | 1.0 |
| **PSNR** | Peak Signal-to-Noise Ratio | Relación señal-ruido (basado en MSE) | dB (típicamente 20-40) | Mayor es mejor |
| **ICC** | Image Correlation Coefficient | Correlación lineal entre σ_pred y σ_real | -1 a 1 | 1.0 |
| **DC** | Dice Coefficient | Superposición de regiones binarizadas | 0-1 | 1.0 |
| **RIE** | Relative Image Error | Error relativo normalizado | 0-∞ | 0.0 |
| **RLE** | Relative Location Error | Error relativo de localización | 0-∞ | 0.0 |

**Fórmulas clave:**

- **SSIM** (por ventana):
  \[
  \text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
  \]
  donde \( \mu \) = media, \( \sigma \) = varianza, \( \sigma_{xy} \) = covarianza, \( C_1, C_2 \) = constantes de estabilidad. [27][34][36][37][39]

- **PSNR**:
  \[
  \text{PSNR} = 10 \cdot \log_{10}\left(\frac{\text{MAX}_\sigma^2}{\text{MSE}}\right) = 10 \cdot \log_{10}\left(\frac{100^2}{\text{MSE}}\right)
  \]
  Típicamente 25-35 dB es bueno en EIT. [34][36][37][38][39]

- **ICC**:
  \[
  \text{ICC} = \frac{\sum_i (\sigma_{\text{pred},i} - \bar{\sigma}_{\text{pred}})(\sigma_{\text{real},i} - \bar{\sigma}_{\text{real}})}{\sqrt{\sum_i (\sigma_{\text{pred},i} - \bar{\sigma}_{\text{pred}})^2 \sum_i (\sigma_{\text{real},i} - \bar{\sigma}_{\text{real}})^2}}
  \]

- **Dice Coefficient** (para imágenes binarizadas):
  \[
  \text{DC} = \frac{2 |A \cap B|}{|A| + |B|}
  \]
  donde A = σ_real > umbral, B = σ_pred > umbral. [18]

**Referencias recientes:**
- Tanyu et al. (2023): "Electrical Impedance Tomography: A Fair Comparative Study on Deep Learning and Analytic-based Approaches" (arXiv) [18][21]
- Wu et al. (2021): "High-resolution and robust shape reconstructions with multiphase conductivity for EIT lung imaging" [25]
- Varios papers 2023-2025 usan SSIM + PSNR + RMSE + ICC como suite estándar. [16][34][36][37][39]

---

### 2.3 Suite de Métricas Recomendada para Tu Paper

Para máxima relevancia y comparabilidad, implementa **esta suite de 12 métricas**:

| Categoría | Métricas | Prioridad |
|-----------|----------|-----------|
| **Pixel-a-pixel** (ya tienes) | MAE, MAPE, SMAPE, RMSE, NRMSE | ✅ Alta |
| **GREIT** (geometría + contraste) | AR, PE, RES, SD, RNG | ✅ **Alta (obligatorio para EIT)** |
| **Similitud estructural** (visión) | SSIM/MSSIM, PSNR, ICC, DC | ✅ Media-Alta |
| **Clasificación** (ya tienes) | Accuracy (σ≥40), Cohen's κ | ✅ Media |

**Justificación:**
- **GREIT** es citado en >80% de papers de EIT desde 2009. Sin estas métricas, tu paper será rechazado por "falta de estándares del campo". [17][19][20][23][24][28][29][30][31][35][40]
- **SSIM/PSNR** son esperados en papers de deep learning (2020+). [16][25][27][34][36][37][38][39]
- **ICC/DC** son comunes en comparaciones justas DL vs métodos analíticos. [16][18][25]

---

## 3. Estudio de Ablación

Para aislar efectos y responder preguntas específicas, ejecutar **4 experimentos de ablación**:

### Ablación 1: Efecto del Patrón de Inyección (Custom vs Adj+Mono)

| Modelo | Dataset | Patrón | Pregunta |
|--------|---------|--------|----------|
| M1 | C (Sintético) | Adjacent+Mono | ¿Cuánto mejora M1 con Custom? |
| M1 | D (Sintético) | Custom | **Línea base de tu proyecto** |

**Métrica clave:** ΔNRMSE = NRMSE(C) - NRMSE(D). Esperas >30% mejora.

---

### Ablación 2: Efecto de la Arquitectura (M1 vs Paper ANN)

| Modelo | Dataset | Arquitectura | Pregunta |
|--------|---------|--------------|----------|
| Paper ANN | A (Original) | 1 capa, 369 hidden | ¿Paper ANN reproduce resultados? |
| Paper ANN | B (Original) | 1 capa, 369 hidden | ¿Custom mejora Paper ANN? |
| M1 | A (Original) | 4 capas, 2.1M params | ¿M1 mejora con mismo patrón? |
| M1 | B (Original) | 4 capas, 2.1M params | **Mejor combinación esperada** |

**Métrica clave:** ΔNRMSE = NRMSE(ANN) - NRMSE(M1) para cada patrón.

---

### Ablación 3: Efecto del Universo de Datos (Original vs Sintético)

| Modelo | Dataset | Universo | Pregunta |
|--------|---------|----------|----------|
| M1 | B (Original) | Original | ¿Generaliza M1 entre universos? |
| M1 | D (Sintético) | Sintético | ¿Sintético es proxy válido? |

**Métrica clave:** ΔNRMSE = NRMSE(B) - NRMSE(D). Si <10%, sintético es buen proxy.

---

### Ablación 4: Robustez por Forma (Breakdown 6 formas)

| Forma | M1 en D (Custom) | Paper ANN en B (Custom) | ΔNRMSE | ΔMAPE |
|-------|------------------|-------------------------|--------|-------|
| filiforme | NRMSE, MAPE | NRMSE, MAPE | Mejora M1 | Mejora M1 |
| concave | ... | ... | ... | ... |
| star | ... | ... | ... | ... |
| dominant | ... | ... | ... | ... |
| near_boundary | ... | ... | ... | ... |
| **close_pair** | ... | ... | **Esperas máxima** | **Esperas 55×** |

**Métrica clave:** Tabla comparativa por forma. Gráfico de barras agrupadas (M1 vs ANN por forma).

---

## 4. Visualizaciones Recomendadas para Publicación

### 4.1 Ya Implementadas (Fase 4)

| Figura | Archivo | Uso |
|--------|---------|-----|
| Scatter σ_real vs σ_pred | `01_scatter.png` | ✅ Mantener |
| Barras agrupadas métricas | `02_barras.png` | ✅ Mantener |
| Boxplots NRMSE | `03_boxplot_nrmse.png` | ✅ Mantener |
| Desglose por forma | `04_desglose_formas.png` | ✅ Mantener |

---

### 4.2 Nuevas Visualizaciones (Obligatorias para Paper)

| Figura | Descripción | Herramienta | Prioridad |
|--------|-------------|-------------|-----------|
| **Mapas de calor σ** | Malla 2D: σ_real, σ_pred, error (3 columnas × N filas por forma) | Matplotlib `imshow` con colormap divergente (RdBu_r) | ✅ **Alta** |
| **Perfil 1D** | Corte horizontal/vertical: σ_real vs σ_pred (líneas) | Matplotlib `plot` | ✅ Alta |
| **Curvas de aprendizaje** | Train/Val Loss por epoch: ANN vs M1 (2 líneas por gráfico) | Matplotlib `plot` | ✅ Media |
| **Histograma de errores** | Distribución de |σ_pred - σ_real|: ANN vs M1 | Matplotlib `hist` | ✅ Media |
| **Matriz de correlación** | Heatmap: correlación entre 12 métricas | Seaborn `heatmap` | ✅ Baja |

**Ejemplo de mapa de calor (3 columnas):**

[σ_real] [σ_pred] [|error|]
(malla) (malla) (malla)

- Colormap: `viridis` para σ, `RdBu_r` para error.
- Incluir colorbar con escala [1, 100] para σ, [0, 20] para error.

---

### 4.3 PCA/t-SNE: ¿Vale la pena?

**Respuesta corta:** **No es prioritario** para tu objetivo (comparación de patrones + arquitecturas).

**Respuesta detallada:**
- **PCA/t-SNE** se usa en literatura de EIT+DL para:
  1. Visualizar **separabilidad de clases** (formas) en el espacio de features. [25]
  2. Mostrar que Custom **inyecta más información discriminativa** que Adj+Mono.
  3. Justificar por qué un modelo performa mejor (features más separables).

- **En tu caso:**
  - ✅ **Pros:** Podrías mostrar que los 337 features de Custom separan mejor las 6 formas que los 432 de Adj+Mono.
  - ❌ **Contras:** No responde tu pregunta principal (¿Custom > Adj+Mono? ¿M1 > ANN?). Es **decorativo**, no conclusivo.
  - ⏱️ **Costo:** 2-3 horas de implementación + interpretación subjetiva.

**Recomendación:** **Omitir en primera instancia**. Si el paper es rechazado por "falta de análisis de features", añadir como material suplementario. Prioriza mapas de calor y curvas de aprendizaje.

**Referencia:** Solo 1 de 20 papers revisados (Wu et al., 2021) usa PCA/t-SNE en contexto EIT+DL. [25] No es estándar.

---

## 5. Plan de Ejecución (Scripts + Experimentos)

### 5.1 Scripts a Crear

| Script | Función | Prioridad |
|--------|---------|-----------|
| `paper_ann.py` | Entrenar Paper ANN (Escenario A + B) | ✅ **Crítico** |
| `imagen_metrics.py` | Calcular 12 métricas (GREIT + SSIM/PSNR/ICC/DC) | ✅ **Crítico** |
| `paper_comparison.py` | Comparar ANN vs M1 (Escenario B) + ablasiones | ✅ **Crítico** |
| `plot_heatmaps.py` | Generar mapas de calor σ_real, σ_pred, error | ✅ Alta |
| `plot_learning_curves.py` | Curvas train/val loss por epoch | ✅ Media |
| `plot_pca_tsne.py` | (Opcional) PCA/t-SNE de features | ⏳ Baja |

---

### 5.2 Orden de Ejecución

**Semana 1: Reproducción Paper ANN (Escenario A)**
1. Implementar `paper_ann.py` con configuración exacta (SGD, lr=1.0, scaling [-1,1]).
2. Entrenar en dataset A (split fijo).
3. Evaluar con métricas del paper (RMSE, MAE, Accuracy, κ).
4. **Validar:** Si resultados están dentro de ±10% del paper, continuar. Si no, depurar.

**Semana 2: Comparación Justa (Escenario B)**
1. Modificar `paper_ann.py` para Escenario B (AdamW, lr=1e-3, StandardScaler).
2. Entrenar **Paper ANN + M1** en datasets A y B (4 modelos total).
3. Evaluar con **12 métricas** (implementar `imagen_metrics.py`).
4. Generar visualizaciones: scatter, barras, boxplots, mapas de calor.

**Semana 3: Ablaciones + Métricas GREIT**
1. Ejecutar Ablaciones 1-4 (entrenar modelos faltantes si aplica).
2. Implementar **GREIT** (AR, PE, RES, SD, RNG) en `imagen_metrics.py`.
3. Calcular **SSIM, PSNR, ICC, DC**.
4. Generar tabla comparativa completa (12 métricas × 4 modelos × 2 datasets).

**Semana 4: Redacción del Paper**
1. Estructura: Intro, Métodos, Resultados, Discusión, Conclusión.
2. Figuras: 6-8 figuras clave (mapas de calor, barras, curvas, tablas).
3. Tablas: 2-3 tablas (métricas globales, breakdown por forma, ablasiones).
4. Referencias: 30-40 papers (incluir GREIT, DL+EIT surveys 2020-2025).

---

## 6. Conferencias Objetivo (Realistas)

Dado que es tu primer paper y el proyecto es sólido pero no revolucionario, estas son **conferencias realistas** de bajo/medio rango:

| Conferencia | Área | Rank | Deadline típico | Aceptación |
|-------------|------|------|-----------------|------------|
| **EMBC** (IEEE Engineering in Medicine and Biology Conference) | Biomedicina | B | Abril-Mayo | ~50% |
| **ICIP** (IEEE International Conference on Image Processing) | Procesamiento de imágenes | B | Febrero-Marzo | ~45% |
| **ICPR** (International Conference on Pattern Recognition) | ML/Visión | B | Abril-Mayo | ~40% |
| **IJCNN** (International Joint Conference on Neural Networks) | Redes neuronales | B | Enero-Febrero | ~50% |
| **EIT Conference** (International Conference on Biomedical Applications of EIT) | **EIT específico** | C | Variable | ~60% |
| **SENSORDEVICES** (IEEE Sensors Applications) | Sensores | C | Marzo-Abril | ~55% |

**Recomendación:** **EIT Conference** (si hay edición en 2027) es la mejor opción: audiencia especializada, valoran métricas GREIT, menor competencia. [17][19][20]

**Alternativa:** **EMBC** o **ICIP** si quieres audiencia más amplia (biomedicina o visión).

---

## 7. Checklist Final

### Antes de Empezar
- [ ] Leer paper original (Aller et al., 2023) completo (sección de métodos). [1]
- [ ] Leer GREIT paper (Adler et al., 2009) para entender métricas. [17][20]
- [ ] Leer survey DL+EIT (Tanyu et al., 2023) para contexto. [18][21]

### Scripts
- [ ] `paper_ann.py` (Escenario A + B)
- [ ] `imagen_metrics.py` (12 métricas: 5 GREIT + 4 visión + 3 pixel)
- [ ] `paper_comparison.py` (tablas + ablasiones)
- [ ] `plot_heatmaps.py` (mapas 2D σ)
- [ ] `plot_learning_curves.py` (train/val loss)

### Experimentos
- [ ] Escenario A: Reproducir paper ANN (validar ±10%)
- [ ] Escenario B: ANN vs M1 (mismos hiperparámetros)
- [ ] Ablaciones 1-4
- [ ] Métricas completas (12 métricas × 4 modelos × 2 datasets)

### Paper
- [ ] Estructura (Intro, Métodos, Resultados, Discusión)
- [ ] Figuras (6-8)
- [ ] Tablas (2-3)
- [ ] Referencias (30-40)
- [ ] Revisión por compañero (si es posible)
- [ ] Envío a conferencia (deadline)

---

## 8. Referencias Clave

1. **Aller et al. (2023):** "Study and comparison of different Machine Learning-based approaches to solve the inverse problem in Electrical Impedance Tomographies". *Neural Computing and Applications* 35:5465–5477. DOI: 10.1007/s00521-022-07988-7 [1][3][5]
2. **Adler et al. (2009):** "GREIT: a unified approach to 2D linear EIT reconstruction of lung images". *Physiological Measurement* 30(6):S35-S55. DOI: 10.1088/0967-3334/30/6/S03 [17][20][30]
3. **Tanyu et al. (2023):** "Electrical Impedance Tomography: A Fair Comparative Study on Deep Learning and Analytic-based Approaches". arXiv:2310.18636 [18][21]
4. **Grychtol et al. (2016):** "3D EIT image reconstruction with GREIT". *Physiological Measurement* 37(6):811-833. [19][29]
5. **EIDORS:** Software open-source para EIT (implementación GREIT). https://eidors3d.sourceforge.net/ [23][32][33][35]
6. **Wu et al. (2021):** "High-resolution and robust shape reconstructions with multiphase conductivity for EIT lung imaging". *Frontiers in Bioengineering and Biotechnology*. [25]

---

**Próximo paso inmediato:** Crear `paper_ann.py` con configuración del Escenario A y entrenar primer modelo. Validar resultados contra el paper antes de continuar.