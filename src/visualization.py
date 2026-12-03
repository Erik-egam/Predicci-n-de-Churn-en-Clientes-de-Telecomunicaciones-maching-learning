# -*- coding: utf-8 -*-
"""
Módulo de visualización - Telco Customer Churn
==============================================

Genera gráficos adicionales de análisis exploratorio y diagnóstico
de modelos que no se cubren en los módulos de preprocesamiento y modelado.

Salidas en outputs/figures/:
    - pairplot_variables_numericas.png
    - curvas_aprendizaje_*.png (una por modelo)
    - umbral_decision_churn.png
    - distribucion_probabilidades.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import learning_curve, ShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def cargar_datos_preprocesados() -> tuple:
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test


def cargar_datos_completo() -> pd.DataFrame:
    """Carga el dataset preprocesado completo para análisis exploratorio."""
    return pd.read_csv(PROCESSED_DIR / "Telco_Customer_Churn_preprocesado.csv")


def pairplot_variables_numericas(df: pd.DataFrame) -> None:
    """Pairplot de las variables numéricas principales coloreado por Churn."""
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    cols_existentes = [c for c in cols if c in df.columns]
    if "Churn" not in df.columns or len(cols_existentes) < 2:
        print("No se pueden generar pairplot: faltan columnas.")
        return

    g = sns.pairplot(
        df[cols_existentes + ["Churn"]],
        hue="Churn",
        palette="Set1",
        diag_kind="kde",
        plot_kws={"alpha": 0.6, "s": 20},
    )
    g.fig.suptitle("Pairplot - Variables Numéricas vs Churn", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pairplot_variables_numericas.png", dpi=150)
    plt.close()
    print("Pairplot guardado en outputs/figures/")


def curvas_aprendizaje(X_train, y_train) -> None:
    """Genera curvas de aprendizaje para cada modelo."""
    modelos = {
        "RegresionLogistica": LogisticRegression(max_iter=5000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", max_iter=2000, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }

    cv = ShuffleSplit(n_splits=3, test_size=0.2, random_state=42)
    train_sizes = np.linspace(0.1, 1.0, 5)

    for nombre, modelo in modelos.items():
        train_sizes_abs, train_scores, test_scores = learning_curve(
            modelo, X_train, y_train, cv=cv, train_sizes=train_sizes,
            scoring="accuracy", n_jobs=-1
        )

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)

        plt.figure(figsize=(7, 5))
        plt.plot(train_sizes_abs, train_mean, "o-", color="blue", label="Entrenamiento")
        plt.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15, color="blue")
        plt.plot(train_sizes_abs, test_mean, "o-", color="green", label="Validación")
        plt.fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std, alpha=0.15, color="green")
        plt.xlabel("Tamaño del conjunto de entrenamiento")
        plt.ylabel("Accuracy")
        plt.title(f"Curva de Aprendizaje - {nombre}")
        plt.legend(loc="best")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"curva_aprendizaje_{nombre}.png", dpi=150)
        plt.close()

    print("Curvas de aprendizaje guardadas en outputs/figures/")


def distribucion_probabilidades(y_test, modelos_probs: list) -> None:
    """Gráfico de distribución de probabilidades predichas por clase real."""
    plt.figure(figsize=(8, 5))
    for nombre, y_prob in modelos_probs:
        sns.kdeplot(y_prob[y_test == 0], label=f"{nombre} - No Churn", fill=True, alpha=0.3)
        sns.kdeplot(y_prob[y_test == 1], label=f"{nombre} - Churn", fill=True, alpha=0.3)
    plt.xlabel("Probabilidad predicha de Churn")
    plt.ylabel("Densidad")
    plt.title("Distribución de Probabilidades Predichas por Clase Real")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "distribucion_probabilidades.png", dpi=150)
    plt.close()
    print("Distribución de probabilidades guardada en outputs/figures/")


def analizar_umbral_decision(y_test, y_prob, nombre_modelo="Regresión Logística") -> None:
    """Analiza cómo varían precision/recall/f1 según el umbral de decisión."""
    umbrales = np.linspace(0, 1, 101)
    precisiones = []
    recalls = []
    f1s = []

    for umbral in umbrales:
        y_pred_umbral = (y_prob >= umbral).astype(int)
        tp = np.sum((y_pred_umbral == 1) & (y_test == 1))
        fp = np.sum((y_pred_umbral == 1) & (y_test == 0))
        fn = np.sum((y_pred_umbral == 0) & (y_test == 1))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

        precisiones.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    plt.figure(figsize=(8, 5))
    plt.plot(umbrales, precisiones, label="Precisión", color="blue")
    plt.plot(umbrales, recalls, label="Recall", color="green")
    plt.plot(umbrales, f1s, label="F1-Score", color="red")
    plt.axvline(x=0.5, color="black", linestyle="--", label="Umbral 0.5 (por defecto)")
    plt.xlabel("Umbral de decisión")
    plt.ylabel("Métrica")
    plt.title(f"Métricas vs Umbral de Decisión - {nombre_modelo}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "umbral_decision_churn.png", dpi=150)
    plt.close()
    print("Gráfico de umbral de decisión guardado en outputs/figures/")


def ejecutar_visualizaciones_adicionales() -> None:
    """Ejecuta todas las visualizaciones adicionales."""
    print("\n" + "=" * 70)
    print("VISUALIZACIONES ADICIONALES")
    print("=" * 70)

    X_train, X_test, y_train, y_test = cargar_datos_preprocesados()
    df_completo = cargar_datos_completo()

    # Pairplot
    pairplot_variables_numericas(df_completo)

    # Curvas de aprendizaje
    curvas_aprendizaje(X_train, y_train)

    # Para distribución de probabilidades y umbral, usamos Regresión Logística
    # como ejemplo (requiere re-entrenar o cargar modelo). Aquí re-entrenamos rápido.
    from sklearn.linear_model import LogisticRegression
    modelo_lr = LogisticRegression(max_iter=5000, random_state=42)
    modelo_lr.fit(X_train, y_train)
    prob_lr = modelo_lr.predict_proba(X_test)[:, 1]

    distribucion_probabilidades(y_test, [("Regresión Logística", prob_lr)])
    analizar_umbral_decision(y_test, prob_lr, "Regresión Logística")

    print("\nVisualizaciones adicionales completadas.")


if __name__ == "__main__":
    ejecutar_visualizaciones_adicionales()
