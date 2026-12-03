# Telco Customer Churn - Predicción de Abandono de Clientes

## Descripción del proyecto

Este proyecto aplica técnicas de **limpieza de datos, preprocesamiento y Machine Learning** al dataset `Telco-Customer-Churn.csv` con el objetivo de predecir si un cliente abandonará el servicio (**Churn** = Sí/No), es decir, un problema de **clasificación binaria**.

El dataset contiene información de clientes de una compañía de telecomunicaciones, incluyendo servicios contratados, tipo de contrato, método de pago, cargos mensuales y totales, y la variable objetivo `Churn`.

### Columnas del dataset

| Columna | Descripción |
|---------|-------------|
| `customerID` | Identificador del cliente (eliminado, no predictivo) |
| `gender` | Género del cliente |
| `SeniorCitizen` | ¿Es adulto mayor? (0/1) |
| `Partner` | ¿Tiene pareja? |
| `Dependents` | ¿Tiene dependientes? |
| `tenure` | Antigüedad en meses |
| `PhoneService` | ¿Tiene servicio telefónico? |
| `MultipleLines` | ¿Tiene múltiples líneas? |
| `InternetService` | Tipo de servicio de internet (DSL, Fiber optic, No) |
| `OnlineSecurity` | Seguridad en línea |
| `OnlineBackup` | Copia de seguridad en línea |
| `DeviceProtection` | Protección de dispositivo |
| `TechSupport` | Soporte técnico |
| `StreamingTV` | Streaming de TV |
| `StreamingMovies` | Streaming de películas |
| `Contract` | Tipo de contrato (Month-to-month, One year, Two year) |
| `PaperlessBilling` | Facturación sin papel |
| `PaymentMethod` | Método de pago |
| `MonthlyCharges` | Cargo mensual |
| `TotalCharges` | Cargo total |
| `Churn` | **Variable objetivo**: ¿Abandonó el servicio? (Yes/No) |

---

## Archivos del proyecto

| Archivo | Propósito |
|---------|-----------|
| `Telco-Customer-Churn.csv` | Dataset original |
| `Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py` | EDA, limpieza, preprocesamiento y guardado de datasets listos para modelado |
| `procesamiento_2026-2_algoritmos.py` | Entrenamiento y evaluación de algoritmos de clasificación binaria |
| `README.md` | Este reporte |

---

## Preprocesamiento realizado (`Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py`)

El script ejecuta los siguientes pasos:

1. **Carga del dataset** `Telco-Customer-Churn.csv` y exploración inicial (`head`, `info`, `describe`, conteo de clases de `Churn`).
2. **Análisis Exploratorio de Datos (EDA)**: conteo de valores nulos por columna y visualización con mapa de calor (`heatmap`).
3. **Tratamiento de valores faltantes**: la columna `TotalCharges` se convierte a numérico (`pd.to_numeric` con `errors='coerce'`), detectando celdas vacías que se imputan con la **mediana**.
4. **Eliminación de columnas irrelevantes**: se elimina `customerID` porque es un identificador sin valor predictivo.
5. **Codificación de variables categóricas**:
   - `Churn` se codifica como binaria: `Yes = 1`, `No = 0` (`LabelEncoder`).
   - Las restantes columnas categóricas se codifican con **One-Hot Encoding** (`pd.get_dummies` con `drop_first=True`) para evitar multicolinealidad.
6. **División train/test estratificada** (80% train / 20% test) preservando la proporción de clases en `Churn`.
7. **Estandarización** de variables numéricas con `StandardScaler` (media = 0, desviación estándar = 1).
8. **Guardado** de los archivos preprocesados: `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` y `Telco_Customer_Churn_preprocesado.csv`.

---

## Algoritmos aplicados (`procesamiento_2026-2_algoritmos.py`)

Dado que el problema es de **clasificación binaria**, se aplicaron únicamente algoritmos de clasificación. Cada uno se entrenó sobre `X_train`/`y_train`, se evaluó sobre `X_test`/`y_test`, y se reportaron **accuracy**, **matriz de confusión**, **reporte de clasificación** y **ROC AUC**.

### Modelos implementados

| # | Algoritmo | Tipo | Justificación |
|---|-----------|------|---------------|
| 1 | Regresión Logística | Clasificación binaria | Línea base interpretable para clasificación binaria. |
| 2 | K-Nearest Neighbors (KNN) | Clasificación | Clasifica según la clase de los vecinos más cercanos. |
| 3 | Support Vector Machine (SVM) | Clasificación binaria | Separa clases mediante un hiperplano óptimo (kernel RBF). |
| 4 | Red Neuronal MLPClassifier | Clasificación | Perceptrón multicapa con capas ocultas (64, 32) y activación ReLU. |
| 5 | Random Forest Classifier | Clasificación | Ensamble de árboles de decisión; permite ver importancia de variables. |

### Algoritmos DESCARTADOS y por qué

| Algoritmo | Motivo de descarte |
|-----------|-------------------|
| Regresión Lineal | Predice un valor continuo, no una clase binaria. |
| Gaussian Process Regressor | Es de regresión, no clasificación. |
| Random Forest Regressor | Es de regresión. |
| MLPRegressor | Es de regresión. |
| Clustering Jerárquico | Aprendizaje no supervisado; no predice la etiqueta `Churn`. |
| PCA | Técnica de reducción de dimensionalidad, no es clasificador por sí mismo. |

### Resultados obtenidos

Cada modelo muestra:
- **Accuracy** (exactitud global).
- **Matriz de confusión** (verdaderos positivos, verdaderos negativos, falsos positivos, falsos negativos).
- **Reporte de clasificación** (precisión, recall, f1-score por clase).
- **ROC AUC** (área bajo la curva ROC).
- **Curva ROC comparativa** de todos los modelos.
- **Gráfico de barras comparativo de accuracy**.
- **Importancia de variables** (Random Forest).

Al final del script se imprime una tabla comparativa ordenada por accuracy descendente.

---

## Cómo ejecutar

Requisitos: `pandas`, `scikit-learn`, `numpy`, `matplotlib`, `seaborn`.

1. Ejecutar primero el preprocesamiento:
   ```bash
   python Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py
   ```
   Esto genera los archivos `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`.

2. Ejecutar luego los algoritmos de clasificación:
   ```bash
   python procesamiento_2026-2_algoritmos.py
   ```

> Nota: si los archivos preprocesados no existen, el segundo script intenta cargar `Telco_Customer_Churn_preprocesado.csv` y realiza la división internamente.

---

## Conclusión

El proyecto transforma el dataset crudo de churn en un dataset limpio, codificado y escalado, listo para modelado supervisado. Se entrenaron y compararon cinco algoritmos de clasificación binaria, seleccionando únicamente aquellos pertinentes al problema de predicción de abandono de clientes (`Churn`). Los resultados permiten identificar qué factores influyen más en la churn (vía importancia de variables de Random Forest) y qué modelo ofrece mejor desempeño para desplegar en producción.
