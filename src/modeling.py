# -*- coding: utf-8 -*-
"""
Módulo de modelado - Telco Customer Churn
=========================================

Entrena y evalúa 5 algoritmos de clasificación binaria sobre los datos
preprocesados de churn.

Entradas (en data/processed/):
    X_train.csv, X_test.csv, y_train.csv, y_test.csv

Salidas:
    - Métricas impresas en consola y guardadas en logs/
    - Gráficos en outputs/figures/ (matrices de confusión, curva ROC,
      curva Precision-Recall, importancia de variables, comparativa accuracy)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "outputs" / "figures"
LOGS_DIR = ROOT / "logs"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

MODELOS_DIR = ROOT / "models"
MODELOS_DIR.mkdir(parents=True, exist_ok=True)

resultados = []


def cargar_datos():
    """Carga los datasets preprocesados."""
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze("columns")
    print(f"Datos cargados: X_train {X_train.shape}, X_test {X_test.shape}")
    return X_train, X_test, y_train, y_test


def evaluar_modelo(nombre, modelo, X_test, y_test, y_pred, y_prob=None):
    """Evalúa un modelo, imprime métricas, guarda matriz de confusión y resultados."""
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'=' * 70}")
    print(f"MODELO: {nombre}")
    print(f"{'=' * 70}")
    print(f"Accuracy : {acc:.4f}")

    auc = None
    ap = None
    if y_prob is not None:
        auc = roc_auc_score(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        print(f"ROC AUC  : {auc:.4f}")
        print(f"AP (PR)  : {ap:.4f}")

    print("\nReporte de clasificación:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusión - {nombre}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"cm_{nombre.lower().replace(' ', '_')}.png", dpi=150)
    plt.close()

    resultados.append({
        "modelo": nombre,
        "accuracy": acc,
        "roc_auc": auc,
        "average_precision": ap,
    })
    return acc, auc, ap, y_prob


def entrenar_regresion_logistica(X_train, y_train, X_test, y_test):
    modelo = LogisticRegression(max_iter=5000, random_state=42)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    evaluar_modelo("Regresión Logística", modelo, X_test, y_test, pred, prob)
    return modelo


def entrenar_knn(X_train, y_train, X_test, y_test):
    modelo = KNeighborsClassifier(n_neighbors=5)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    evaluar_modelo("K-Nearest Neighbors (KNN)", modelo, X_test, y_test, pred, prob)
    return modelo


def entrenar_svm(X_train, y_train, X_test, y_test):
    modelo = SVC(kernel="rbf", probability=True, random_state=42)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    evaluar_modelo("Support Vector Machine (SVM)", modelo, X_test, y_test, pred, prob)
    return modelo


def entrenar_mlp(X_train, y_train, X_test, y_test):
    modelo = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42,
    )
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    evaluar_modelo("Red Neuronal MLPClassifier", modelo, X_test, y_test, pred, prob)
    return modelo


def entrenar_random_forest(X_train, y_train, X_test, y_test):
    modelo = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    evaluar_modelo("Random Forest Classifier", modelo, X_test, y_test, pred, prob)
    return modelo


def curvas_roc_y_pr_comparativas(modelos_probs, y_test):
    """Genera curva ROC y curva Precision-Recall comparativas de todos los modelos."""
    # Curva ROC
    plt.figure(figsize=(8, 6))
    for nombre, y_prob in modelos_probs:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{nombre} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Azar (AUC = 0.500)")
    plt.xlabel("Tasa de Falsos Positivos")
    plt.ylabel("Tasa de Verdaderos Positivos")
    plt.title("Curva ROC - Comparación de Modelos")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "curva_roc_comparativa.png", dpi=150)
    plt.close()

    # Curva Precision-Recall
    plt.figure(figsize=(8, 6))
    for nombre, y_prob in modelos_probs:
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        plt.plot(recall, precision, label=f"{nombre} (AP = {ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precisión")
    plt.title("Curva Precision-Recall - Comparación de Modelos")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "curva_precision_recall_comparativa.png", dpi=150)
    plt.close()

    print("Curvas ROC y Precision-Recall guardadas en outputs/figures/")


def comparativa_accuracy():
    """Genera gráfico de barras comparativo de accuracy."""
    df_res = pd.DataFrame(resultados).sort_values(by="accuracy", ascending=False)
    print("\n" + "=" * 70)
    print("COMPARACIÓN FINAL DE ACCURACY")
    print("=" * 70)
    print(df_res.to_string(index=False))

    plt.figure(figsize=(8, 5))
    sns.barplot(x="accuracy", y="modelo", data=df_res, hue="modelo", palette="viridis", legend=False)
    plt.xlabel("Accuracy")
    plt.title("Comparación de Accuracy por Modelo - Telco Churn")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparativa_accuracy.png", dpi=150)
    plt.close()

    # Guardar resultados en CSV
    df_res.to_csv(LOGS_DIR / "resultados_modelos.csv", index=False)
    print("\nResultados guardados en logs/resultados_modelos.csv")
    return df_res


def importancia_variables_random_forest(modelo_rf, X_train):
    """Gráfico de importancia de variables de Random Forest."""
    importancias = modelo_rf.feature_importances_
    indices = np.argsort(importancias)[::-1]

    plt.figure(figsize=(10, 6))
    plt.title("Importancia de Variables - Random Forest")
    plt.bar(range(X_train.shape[1]), importancias[indices], align="center")
    plt.xticks(range(X_train.shape[1]), X_train.columns[indices], rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "importancia_variables_rf.png", dpi=150)
    plt.close()

    print("\nTop 10 variables más importantes (Random Forest):")
    for i in range(10):
        print(f"  {i+1}. {X_train.columns[indices[i]]}: {importancias[indices[i]]:.4f}")


def guardar_modelos(modelos_dict):
    """Guarda los modelos entrenados en models/."""
    for nombre, modelo in modelos_dict.items():
        nombre_archivo = nombre.lower().replace(" ", "_") + ".pkl"
        joblib.dump(modelo, MODELOS_DIR / nombre_archivo)
        print(f"Modelo guardado: models/{nombre_archivo}")


def ejecutar_pipeline() -> None:
    """Ejecuta el entrenamiento y evaluación de todos los modelos."""
    X_train, X_test, y_train, y_test = cargar_datos()

    modelos_dict = {}
    modelos_probs = []

    # 1. Regresión Logística
    modelo_lr = entrenar_regresion_logistica(X_train, y_train, X_test, y_test)
    prob_lr = modelo_lr.predict_proba(X_test)[:, 1]
    modelos_dict["RegresionLogistica"] = modelo_lr
    modelos_probs.append(("Regresión Logística", prob_lr))

    # 2. KNN
    modelo_knn = entrenar_knn(X_train, y_train, X_test, y_test)
    prob_knn = modelo_knn.predict_proba(X_test)[:, 1]
    modelos_dict["KNN"] = modelo_knn
    modelos_probs.append(("KNN", prob_knn))

    # 3. SVM
    modelo_svm = entrenar_svm(X_train, y_train, X_test, y_test)
    prob_svm = modelo_svm.predict_proba(X_test)[:, 1]
    modelos_dict["SVM"] = modelo_svm
    modelos_probs.append(("SVM", prob_svm))

    # 4. MLPClassifier
    modelo_mlp = entrenar_mlp(X_train, y_train, X_test, y_test)
    prob_mlp = modelo_mlp.predict_proba(X_test)[:, 1]
    modelos_dict["MLPClassifier"] = modelo_mlp
    modelos_probs.append(("MLPClassifier", prob_mlp))

    # 5. Random Forest
    modelo_rf = entrenar_random_forest(X_train, y_train, X_test, y_test)
    prob_rf = modelo_rf.predict_proba(X_test)[:, 1]
    modelos_dict["RandomForest"] = modelo_rf
    modelos_probs.append(("Random Forest", prob_rf))

    # Curvas comparativas
    curvas_roc_y_pr_comparativas(modelos_probs, y_test)

    # Comparativa de accuracy
    comparativa_accuracy()

    # Importancia de variables (Random Forest)
    importancia_variables_random_forest(modelo_rf, X_train)

    # Guardar modelos
    guardar_modelos(modelos_dict)

    print("\nProceso de modelado completado exitosamente.")


if __name__ == "__main__":
    ejecutar_pipeline()
