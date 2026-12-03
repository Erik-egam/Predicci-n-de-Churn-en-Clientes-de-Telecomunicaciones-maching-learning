# -*- coding: utf-8 -*-
"""
Módulo de preprocesamiento - Telco Customer Churn
=================================================

Ejecuta EDA, limpieza, codificación, división train/test y estandarización
sobre el dataset Telco-Customer-Churn.csv.

Entrada:
    data/raw/Telco-Customer-Churn.csv

Salidas (en data/processed/):
    X_train.csv, X_test.csv, y_train.csv, y_test.csv,
    Telco_Customer_Churn_preprocesado.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

FIGURES_DIR = ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def cargar_datos(ruta: Path = RAW_DATA) -> pd.DataFrame:
    """Carga el dataset crudo."""
    df = pd.read_csv(ruta)
    print(f"Dataset cargado: {df.shape[0]} filas x {df.shape[1]} columnas")
    return df


def eda(df: pd.DataFrame) -> None:
    """Análisis exploratorio de datos."""
    print("\n" + "=" * 70)
    print("1. ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print("=" * 70)

    print("\nPrimeras 5 filas:")
    print(df.head())

    print("\nInformación general:")
    print(df.info())

    print("\nDescripción estadística (numéricas):")
    print(df.describe())

    print("\nDescripción estadística (categóricas):")
    print(df.describe(include="object"))

    print("\nDistribución de la variable objetivo 'Churn':")
    print(df["Churn"].value_counts())
    print(f"\nPorcentaje de Churn:\n{df['Churn'].value_counts(normalize=True).round(4) * 100}")

    # Gráfico: distribución de Churn
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn", hue="Churn", palette="Set2", legend=False)
    plt.title("Distribución de Clientes por Churn")
    plt.xlabel("Churn (Sí/No)")
    plt.ylabel("Cantidad de clientes")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_distribucion_churn.png", dpi=150)
    plt.close()

    # Valores nulos
    print("\nValores nulos por columna:")
    print(df.isnull().sum())

    plt.figure(figsize=(10, 5))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
    plt.title("Mapa de valores faltantes (antes de limpieza)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_mapa_valores_faltantes_antes.png", dpi=150)
    plt.close()


def tratar_valores_faltantes(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte TotalCharges a numérico e imputa nulos con la mediana."""
    print("\n" + "=" * 70)
    print("2. TRATAMIENTO DE VALORES FALTANTES")
    print("=" * 70)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    nulos = df["TotalCharges"].isnull().sum()
    print(f"Valores nulos detectados en 'TotalCharges' tras conversión: {nulos}")

    mediana = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(mediana)
    print(f"Valores nulos imputados con la mediana ({mediana:.2f})")

    print("\nValores nulos por columna tras imputación:")
    print(df.isnull().sum())

    plt.figure(figsize=(10, 5))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
    plt.title("Mapa de valores faltantes (después de imputación)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_mapa_valores_faltantes_despues.png", dpi=150)
    plt.close()

    return df


def eliminar_columnas_irrelevantes(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina customerID por no aportar valor predictivo."""
    print("\n" + "=" * 70)
    print("3. ELIMINACIÓN DE COLUMNAS IRRELEVANTES")
    print("=" * 70)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
        print("Columna 'customerID' eliminada.")

    print(f"\nColumnas tras la limpieza ({df.shape[1]}):")
    print(df.columns.tolist())
    return df


def codificar_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica Churn como binario y aplica One-Hot Encoding al resto de categóricas."""
    print("\n" + "=" * 70)
    print("4. CODIFICACIÓN DE VARIABLES CATEGÓRICAS")
    print("=" * 70)

    le_churn = LabelEncoder()
    df["Churn"] = le_churn.fit_transform(df["Churn"])
    print("Variable objetivo 'Churn' codificada: Yes=1, No=0")

    columnas_categoricas = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"\nColumnas categóricas a codificar: {columnas_categoricas}")

    df = pd.get_dummies(df, columns=columnas_categoricas, drop_first=True)
    print(f"\nDimensiones tras codificación: {df.shape[0]} filas x {df.shape[1]} columnas")
    return df


def dividir_y_estandarizar(df: pd.DataFrame):
    """Divide en train/test estratificado y estandariza con StandardScaler."""
    print("\n" + "=" * 70)
    print("5. DIVISIÓN TRAIN / TEST ESTRATIFICADA Y ESTANDARIZACIÓN")
    print("=" * 70)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test : {X_test.shape},  y_test : {y_test.shape}")
    print(f"\nDistribución Churn en train:\n{y_train.value_counts(normalize=True).round(4) * 100}")
    print(f"\nDistribución Churn en test :\n{y_test.value_counts(normalize=True).round(4) * 100}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

    print("\nVariables numéricas estandarizadas (media=0, desv.=1).")
    return X_train_scaled, X_test_scaled, y_train, y_test


def guardar_datos(X_train, X_test, y_train, y_test, df_completo: pd.DataFrame) -> None:
    """Guarda los datasets preprocesados en data/processed/."""
    print("\n" + "=" * 70)
    print("6. GUARDADO DE DATASETS PREPROCESADOS")
    print("=" * 70)

    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)
    df_completo.to_csv(PROCESSED_DIR / "Telco_Customer_Churn_preprocesado.csv", index=False)

    print("Archivos guardados en data/processed/:")
    for f in ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv", "Telco_Customer_Churn_preprocesado.csv"]:
        print(f"  - {f}")


def eda_avanzado(df: pd.DataFrame) -> None:
    """Gráficos exploratorios adicionales: boxplots, countplots, correlación."""
    print("\n" + "=" * 70)
    print("7. EDA AVANZADO - GRÁFICOS EXPLORATORIOS")
    print("=" * 70)

    # Boxplots de variables numéricas vs Churn
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.boxplot(data=df, x="Churn", y=col, ax=ax, hue="Churn", palette="Set2", legend=False)
        ax.set_title(f"{col} vs Churn")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_boxplot_numericas_vs_churn.png", dpi=150)
    plt.close()

    # Countplots de variables categóricas clave vs Churn
    categoricas_clave = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    for ax, col in zip(axes, categoricas_clave):
        sns.countplot(data=df, x=col, hue="Churn", ax=ax, palette="Set1")
        ax.set_title(f"{col} vs Churn")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_countplot_categoricas_vs_churn.png", dpi=150)
    plt.close()

    # Matriz de correlación
    plt.figure(figsize=(12, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Matriz de Correlación - Variables Numéricas")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_matriz_correlacion.png", dpi=150)
    plt.close()

    print("Gráficos EDA guardados en outputs/figures/")


def ejecutar_pipeline() -> tuple:
    """Ejecuta todo el pipeline de preprocesamiento y devuelve los datasets."""
    df = cargar_datos()
    eda(df)
    df = tratar_valores_faltantes(df)
    df = eliminar_columnas_irrelevantes(df)
    # EDA avanzado antes de codificar (mientras aún existen columnas categóricas originales)
    eda_avanzado(df)
    df = codificar_categoricas(df)
    X_train, X_test, y_train, y_test = dividir_y_estandarizar(df)
    guardar_datos(X_train, X_test, y_train, y_test, df)
    print("\nPreprocesamiento completado exitosamente.")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    ejecutar_pipeline()
