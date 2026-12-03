# 📊 Reporte del Estudio: Predicción de Churn en Clientes de Telecomunicaciones

**Proyecto:** IA-Telco_Customer-Churn  
**Fecha:** Diciembre 2026  
**Autor:** rozoa  
**Entorno:** Python 3.14.8, entorno virtual gestionado con `uv`

---

## 1. Información del Proyecto

### 1.1 Objetivo
Desarrollar un modelo de **Machine Learning supervisado** capaz de predecir si un cliente de una compañía de telecomunicaciones abandonará el servicio (**Churn = Sí/No**). Se trata de un problema de **clasificación binaria**.

El objetivo de negocio es identificar clientes con alta probabilidad de churn para poder aplicar campañas de retención proactivas y reducir la pérdida de ingresos.

### 1.2 Alcance
- Carga, limpieza y preprocesamiento del dataset `Telco-Customer-Churn.csv`.
- Análisis exploratorio de datos (EDA).
- Entrenamiento y evaluación de 5 algoritmos de clasificación binaria.
- Comparación de desempeño y selección del mejor modelo.
- Documentación del proceso y decisiones técnicas.

### 1.3 Estructura del repositorio
```
IA-Telco_Customer-Churn/
├── Telco-Customer-Churn.csv              # Dataset original (sin modificar)
├── Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py  # Script de EDA y preprocesamiento
├── procesamiento_2026-2_algoritmos.py   # Script de entrenamiento y evaluación de modelos
├── REPORTE_ESTUDIO.md                    # Este reporte
├── README.md                             # Resumen rápido del proyecto
├── .venv/                                # Entorno virtual (uv)
├── X_train.csv                           # Generado tras preprocesamiento
├── X_test.csv                            # Generado tras preprocesamiento
├── y_train.csv                           # Generado tras preprocesamiento
├── y_test.csv                            # Generado tras preprocesamiento
└── Telco_Customer_Churn_preprocesado.csv # Dataset completo preprocesado
```

---

## 2. Descripción del Dataset

### 2.1 Origen
Archivo: `Telco-Customer-Churn.csv`  
Filas: 7,043 clientes  
Columnas: 21 (incluyendo la variable objetivo)

### 2.2 Diccionario de datos

| Columna | Tipo | Descripción |
|---------|------|-------------|
| `customerID` | string | Identificador único del cliente |
| `gender` | categórica | Género (Female, Male) |
| `SeniorCitizen` | binaria (0/1) | ¿Es adulto mayor? |
| `Partner` | categórica | ¿Tiene pareja? (Yes, No) |
| `Dependents` | categórica | ¿Tiene dependientes? (Yes, No) |
| `tenure` | numérica | Antigüedad en meses como cliente |
| `PhoneService` | categórica | ¿Tiene servicio telefónico? (Yes, No) |
| `MultipleLines` | categórica | ¿Tiene múltiples líneas? (Yes, No, No phone service) |
| `InternetService` | categórica | Tipo de internet (DSL, Fiber optic, No) |
| `OnlineSecurity` | categórica | Seguridad en línea (Yes, No, No internet service) |
| `OnlineBackup` | categórica | Copia de seguridad en línea (Yes, No, No internet service) |
| `DeviceProtection` | categórica | Protección de dispositivo (Yes, No, No internet service) |
| `TechSupport` | categórica | Soporte técnico (Yes, No, No internet service) |
| `StreamingTV` | categórica | Streaming de TV (Yes, No, No internet service) |
| `StreamingMovies` | categórica | Streaming de películas (Yes, No, No internet service) |
| `Contract` | categórica | Tipo de contrato (Month-to-month, One year, Two year) |
| `PaperlessBilling` | categórica | Facturación sin papel (Yes, No) |
| `PaymentMethod` | categórica | Método de pago (Electronic check, Mailed check, Bank transfer, Credit card) |
| `MonthlyCharges` | numérica | Cargo mensual en dólares |
| `TotalCharges` | numérica | Cargo total acumulado en dólares |
| `Churn` | categórica (objetivo) | ¿Abandonó el servicio? (Yes, No) |

### 2.3 Distribución de la variable objetivo
- **No Churn (No):** ~73.46%
- **Churn (Yes):** ~26.54%

Existe un ligero desbalance de clases, por lo que se utilizó **división estratificada** para mantener la proporción en train y test.

### 2.4 Calidad de datos
- La columna `TotalCharges` presentó celdas vacías (espacios en blanco) que fueron detectadas al convertir a numérico.
- No se detectaron filas duplicadas relevantes.
- `customerID` es un identificador sin valor predictivo.

---

## 3. Metodología

El proyecto se dividió en dos scripts principales ejecutados en secuencia:

### Fase 1: Limpieza y Preprocesamiento
(`Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py`)

1. **Carga del dataset** desde `Telco-Customer-Churn.csv`.
2. **Análisis Exploratorio (EDA):**
   - Dimensiones, tipos de datos, estadísticas descriptivas.
   - Distribución de clases de `Churn`.
   - Detección y visualización de valores nulos (mapa de calor).
3. **Tratamiento de valores faltantes:**
   - `TotalCharges` convertido a numérico con `pd.to_numeric(errors='coerce')`.
   - Valores nulos resultantes imputados con la **mediana** de la columna.
4. **Eliminación de columnas irrelevantes:**
   - `customerID` eliminada (identificador sin capacidad predictiva).
5. **Codificación de variables categóricas:**
   - `Churn`: codificación binaria (Yes → 1, No → 0) mediante `LabelEncoder`.
   - Variables categóricas restantes: **One-Hot Encoding** (`pd.get_dummies` con `drop_first=True`) para evitar la trampa de las variables ficticias (multicolinealidad).
6. **División train/test:**
   - 80% entrenamiento / 20% prueba.
   - Estratificada por `Churn` para preservar la proporción de clases.
7. **Estandarización:**
   - `StandardScaler` sobre variables numéricas (media = 0, desviación estándar = 1).
8. **Guardado de artefactos:**
   - `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`
   - `Telco_Customer_Churn_preprocesado.csv`

### Fase 2: Entrenamiento y Evaluación de Modelos
(`procesamiento_2026-2_algoritmos.py`)

1. Carga de los datasets preprocesados.
2. Entrenamiento de 5 algoritmos de clasificación binaria.
3. Evaluación con métricas: **Accuracy**, **ROC AUC**, **Matriz de confusión**, **Reporte de clasificación** (precisión, recall, f1-score).
4. Visualizaciones:
   - Matriz de confusión por modelo.
   - Curva ROC comparativa.
   - Comparativa de accuracy por modelo.
   - Importancia de variables (Random Forest).
5. Tabla comparativa final ordenada por accuracy.

---

## 4. Algoritmos Aplicados

Todos los modelos son de **clasificación binaria**, adecuados para predecir `Churn` (Sí/No).

| # | Algoritmo | Clase sklearn | Hiperparámetros principales |
|---|-----------|---------------|------------------------------|
| 1 | Regresión Logística | `LogisticRegression` | `max_iter=5000`, `random_state=42` |
| 2 | K-Nearest Neighbors | `KNeighborsClassifier` | `n_neighbors=5` |
| 3 | Support Vector Machine | `SVC` | `kernel='rbf'`, `probability=True`, `random_state=42` |
| 4 | Red Neuronal MLP | `MLPClassifier` | `hidden_layer_sizes=(64, 32)`, `activation='relu'`, `max_iter=2000`, `random_state=42` |
| 5 | Random Forest | `RandomForestClassifier` | `n_estimators=200`, `max_depth=None`, `random_state=42`, `n_jobs=-1` |

Cada modelo se entrenó sobre `X_train`/`y_train` y se evaluó sobre `X_test`/`y_test`.

---

## 5. Algoritmos Descartados y Justificación

Se evaluó el conjunto de algoritmos del script original y se descartaron los que no aplican a un problema de **clasificación binaria supervisada**:

| Algoritmo descartado | Tipo original | Motivo de descarte |
|----------------------|---------------|--------------------|
| Regresión Lineal | Regresión | Predice valores continuos, no clases binarias. |
| Gaussian Process Regressor | Regresión | Predice valores continuos con incertidumbre; no es clasificador. |
| Random Forest Regressor | Regresión | Versión de regresión de Random Forest. |
| MLPRegressor | Regresión | Red neuronal para valores continuos. |
| Clustering Jerárquico | No supervisado | No utiliza etiquetas (`Churn`); agrupa sin predecir la clase objetivo. |
| PCA | Reducción de dimensionalidad | Técnica para comprimir variables; no es un clasificador por sí mismo. |

---

## 6. Decisiones de Diseño Tomadas

| Decisión | Razón |
|----------|-------|
| División estratificada 80/20 | Mantiene la proporción de clases (26.54% churn) en train y test, evitando sesgo por desbalance. |
| Imputación de `TotalCharges` con mediana | Robusta ante outliers; la media se vería afectada por valores extremos de cargos totales. |
| One-Hot Encoding con `drop_first=True` | Evita multicolinealidad (trampa de variables ficticias) en modelos lineales y basados en distancia. |
| Estandarización con `StandardScaler` | Requerido por modelos sensibles a escala (Regresión Logística, SVM, KNN, MLP). |
| `n_jobs=-1` en Random Forest | Aprovecha todos los núcleos de CPU para acelerar el entrenamiento de 200 árboles. |
| `probability=True` en SVM | Permite obtener probabilidades para calcular la curva ROC y el ROC AUC. |
| `stratify=y` en train_test_split | Garantiza que ambas particiones tengan la misma tasa de churn. |

---

## 7. Resultados Obtenidos

### 7.1 Comparativa de Accuracy

| Modelo | Accuracy | ROC AUC |
|--------|----------|---------|
| Regresión Logística | 0.8070 | — |
| Random Forest Classifier | 0.8070 | 0.8372 |
| Support Vector Machine (SVM) | 0.7928 | — |
| Red Neuronal MLPClassifier | 0.7480 | 0.7519 |
| K-Nearest Neighbors (KNN) | 0.7473 | — |

### 7.2 Mejor modelo: Empate técnico entre Regresión Logística y Random Forest

Ambos alcanzaron un **accuracy de 0.8070** (80.70%). Sin embargo, **Random Forest** se considera el mejor modelo en la práctica porque:

- Tiene el **mejor ROC AUC (0.8372)**, lo que indica mejor capacidad de discriminación entre clases.
- Proporciona **importancia de variables**, lo que permite interpretar qué factores impulsan el churn.
- Es más robusto a relaciones no lineales entre predictores.

### 7.3 Variables más importantes (Random Forest)

1. `tenure` (antigüedad) — 0.1798
2. `TotalCharges` (cargo total) — 0.1794
3. `MonthlyCharges` (cargo mensual) — 0.1433
4. `InternetService_Fiber optic` — 0.0541
5. `PaymentMethod_Electronic check` — 0.0486
6. `Contract_Two year` — 0.0441
7. `OnlineSecurity_Yes` — 0.0312
8. `Contract_One year` — 0.0280
9. `PaperlessBilling_Yes` — 0.0239
10. `TechSupport_Yes` — 0.0232

**Insight clave:** La antigüedad (`tenure`) y los cargos acumulados/mensuales son los predictores más fuertes de churn. Clientes con poca antigüedad y cargos elevados presentan mayor riesgo de abandono.

---

## 8. Conclusiones

1. El problema de predicción de churn en este dataset es abordable con modelos de clasificación binaria estándar, alcanzando accuracies alrededor del 80%.
2. **Random Forest** es el modelo recomendado por su equilibrio entre desempeño (mejor ROC AUC) e interpretabilidad (importancia de variables).
3. La **antigüedad del cliente (`tenure`)**, los **cargos mensuales y totales**, el **tipo de internet (fibra óptica)** y el **método de pago (cheque electrónico)** son los principales factores asociados al churn.
4. Los modelos de regresión (lineal, Gaussian Process, MLPRegressor, Random Forest Regressor) y las técnicas no supervisadas (clustering jerárquico) no son aplicables a este problema de clasificación binaria.
5. El pipeline está completamente documentado y reproducible mediante la ejecución secuencial de los dos scripts Python.

---

## 9. Cómo Ejecutar el Proyecto

Requisitos: Python 3.10+, `uv`.

```bash
# 1. Crear entorno virtual e instalar dependencias
uv venv
source .venv/bin/activate
uv pip install pandas scikit-learn numpy matplotlib seaborn

# 2. Ejecutar preprocesamiento (genera X_train, X_test, y_train, y_test)
python Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py

# 3. Ejecutar entrenamiento y evaluación de modelos
python procesamiento_2026-2_algoritmos.py
```

> Nota: Los gráficos se muestran usando `matplotlib` con backend `Agg` (sin interfaz gráfica). Si se ejecuta en entorno con pantalla, se pueden visualizar directamente.

---

## 10. Archivos Generados

| Archivo | Descripción |
|---------|-------------|
| `X_train.csv` | Predictores de entrenamiento (estandarizados) |
| `X_test.csv` | Predictores de prueba (estandarizados) |
| `y_train.csv` | Etiquetas de entrenamiento (Churn binario) |
| `y_test.csv` | Etiquetas de prueba (Churn binario) |
| `Telco_Customer_Churn_preprocesado.csv` | Dataset completo preprocesado y codificado |
