# -*- coding: utf-8 -*-
"""
Procesamiento - Machine Learning sobre Telco Customer Churn
============================================================

Objetivo:
    Aplicar algoritmos de CLASIFICACIÓN BINARIA al dataset Telco-Customer-Churn.csv
    para predecir si un cliente abandonará el servicio (Churn = Sí/No).

Algoritmos aplicados (clasificación binaria):
    1. Regresión Logística
    2. K-Nearest Neighbors (KNN)
    3. Support Vector Machine (SVM)
    4. Red Neuronal MLPClassifier
    5. Random Forest Classifier

Algoritmos DESCARTADos (no aplican a este problema):
    - Regresión Lineal, Gaussian Process Regressor, Random Forest Regressor,
      MLPRegressor: son de REGRESIÓN (predicen valor continuo), no clasificación.
    - Clustering Jerárquico: NO SUPERVISADO, no predice la etiqueta Churn.
    - PCA: técnica de reducción de dimensionalidad, no es un clasificador por sí mismo.

Entrada esperada:
    Los archivos generados por Limpieza_preprocesamiento_datos_clase_ULIBRE_IA_2026-1.py:
      X_train.csv, X_test.csv, y_train.csv, y_test.csv

@author: rozoa
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)

# ---------------------------------------------------------------------------
# CARGA DE DATOS PREPROCESADOS
# ---------------------------------------------------------------------------
print("=" * 70)
print("CARGA DE DATOS PREPROCESADOS - Telco Customer Churn")
print("=" * 70)

try:
    X_train = pd.read_csv("X_train.csv")
    X_test = pd.read_csv("X_test.csv")
    y_train = pd.read_csv("y_train.csv").squeeze("columns")
    y_test = pd.read_csv("y_test.csv").squeeze("columns")
    print(f"Datos cargados: X_train {X_train.shape}, X_test {X_test.shape}")
except FileNotFoundError:
    print("Archivos preprocesados no encontrados. Ejecutando preprocesamiento...")
    X = pd.read_csv("Telco_Customer_Churn_preprocesado.csv")
    y = X["Churn"]
    X = X.drop(columns=["Churn"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )

# Almacenar resultados para comparación final
resultados = []

def evaluar_modelo(nombre, y_true, y_pred, y_prob=None, cm_title=""):
    """Evalúa un modelo, imprime métricas, muestra matriz de confusión y guarda resultados."""
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'=' * 70}")
    print(f"MODELO: {nombre}")
    print(f"{'=' * 70}")
    print(f"Accuracy: {acc:.4f}")

    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
            print(f"ROC AUC : {auc:.4f}")
        except Exception:
            pass

    print("\nReporte de clasificación:")
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues")
    plt.title(f"Matriz de Confusión - {cm_title or nombre}")
    plt.tight_layout()
    plt.show()

    resultados.append({"modelo": nombre, "accuracy": acc})
    return acc


# ===========================================================================
# 1. REGRESIÓN LOGÍSTICA
# ===========================================================================
from sklearn.linear_model import LogisticRegression

modelo_lr = LogisticRegression(max_iter=5000, random_state=42)
modelo_lr.fit(X_train, y_train)
pred_lr = modelo_lr.predict(X_test)
prob_lr = modelo_lr.predict_proba(X_test)[:, 1]
evaluar_modelo("Regresión Logística", y_test, pred_lr, y_prob=prob_lr, cm_title="Regresión Logística")

# ===========================================================================
# 2. K-NEAREST NEIGHBORS (KNN)
# ===========================================================================
from sklearn.neighbors import KNeighborsClassifier

modelo_knn = KNeighborsClassifier(n_neighbors=5)
modelo_knn.fit(X_train, y_train)
pred_knn = modelo_knn.predict(X_test)
prob_knn = modelo_knn.predict_proba(X_test)[:, 1]
evaluar_modelo("K-Nearest Neighbors (KNN)", y_test, pred_knn, y_prob=prob_knn, cm_title="KNN")

# ===========================================================================
# 3. SUPPORT VECTOR MACHINE (SVM)
# ===========================================================================
from sklearn.svm import SVC

modelo_svm = SVC(kernel="rbf", probability=True, random_state=42)
modelo_svm.fit(X_train, y_train)
pred_svm = modelo_svm.predict(X_test)
prob_svm = modelo_svm.predict_proba(X_test)[:, 1]
evaluar_modelo("Support Vector Machine (SVM)", y_test, pred_svm, y_prob=prob_svm, cm_title="SVM")

# ===========================================================================
# 4. RED NEURONAL MLPClassifier
# ===========================================================================
from sklearn.neural_network import MLPClassifier

modelo_mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=2000,
    random_state=42,
)
modelo_mlp.fit(X_train, y_train)
pred_mlp = modelo_mlp.predict(X_test)
prob_mlp = modelo_mlp.predict_proba(X_test)[:, 1]
evaluar_modelo("Red Neuronal MLPClassifier", y_test, pred_mlp, y_prob=prob_mlp, cm_title="MLPClassifier")

# ===========================================================================
# 5. RANDOM FOREST CLASSIFIER
# ===========================================================================
from sklearn.ensemble import RandomForestClassifier

modelo_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
modelo_rf.fit(X_train, y_train)
pred_rf = modelo_rf.predict(X_test)
prob_rf = modelo_rf.predict_proba(X_test)[:, 1]
evaluar_modelo("Random Forest Classifier", y_test, pred_rf, y_prob=prob_rf, cm_title="Random Forest")

# Importancia de variables - Random Forest
importancias = modelo_rf.feature_importances_
indices = np.argsort(importancias)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Importancia de Variables - Random Forest")
plt.bar(range(X_train.shape[1]), importancias[indices], align="center")
plt.xticks(range(X_train.shape[1]), X_train.columns[indices], rotation=45, ha="right")
plt.tight_layout()
plt.show()

print("\nTop 10 variables más importantes (Random Forest):")
for i in range(10):
    print(f"  {i+1}. {X_train.columns[indices[i]]}: {importancias[indices[i]]:.4f}")

# ===========================================================================
# CURVA ROC COMPARATIVA
# ===========================================================================
plt.figure(figsize=(8, 6))
for nombre, y_prob in [
    ("Regresión Logística", prob_lr),
    ("KNN", prob_knn),
    ("SVM", prob_svm),
    ("MLPClassifier", prob_mlp),
    ("Random Forest", prob_rf),
]:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{nombre} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Azar (AUC = 0.500)")
plt.xlabel("Tasa de Falsos Positivos")
plt.ylabel("Tasa de Verdaderos Positivos")
plt.title("Curva ROC - Comparación de Modelos (Telco Churn)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===========================================================================
# COMPARACIÓN FINAL DE ACCURACY
# ===========================================================================
print("\n" + "=" * 70)
print("COMPARACIÓN FINAL DE ACCURACY")
print("=" * 70)

df_resultados = pd.DataFrame(resultados).sort_values(by="accuracy", ascending=False)
print(df_resultados.to_string(index=False))

plt.figure(figsize=(8, 5))
sns.barplot(x="accuracy", y="modelo", data=df_resultados, palette="viridis")
plt.xlabel("Accuracy")
plt.title("Comparación de Accuracy por Modelo - Telco Churn")
plt.xlim(0, 1)
plt.tight_layout()
plt.show()

print("\nProceso de modelado completado exitosamente.")
