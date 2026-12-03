# -*- coding: utf-8 -*-
"""
Limpieza y preprocesamiento de datos - Telco Customer Churn
============================================================

Objetivo:
    Preparar el dataset Telco-Customer-Churn.csv para ser utilizado en
    modelos de clasificación binaria (predicción de Churn: Sí/No).

Pasos realizados:
    1. Carga del dataset Telco-Customer-Churn.csv
    2. Análisis Exploratorio de Datos (EDA)
    3. Tratamiento de valores faltantes (TotalCharges)
    4. Eliminación de columnas irrelevantes (customerID)
    5. Codificación de variables categóricas (One-Hot Encoding y binaria)
    6. División train/test estratificada
    7. Estandarización de variables numéricas (StandardScaler)
    8. Guardado de datasets preprocesados para modelado

@author: rozoa
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 1. CARGA DEL DATASET
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. CARGA DEL DATASET Telco-Customer-Churn.csv")
print("=" * 70)

df = pd.read_csv("Telco-Customer-Churn.csv")

print(f"Dimensiones del dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
print("\nPrimeras 5 filas:")
print(df.head())

print("\nInformación general del dataset:")
print(df.info())

print("\nDescripción estadística (numéricas):")
print(df.describe())

print("\nDescripción estadística (categóricas):")
print(df.describe(include="object"))

print("\nDistribución de la variable objetivo 'Churn':")
print(df["Churn"].value_counts())
print(f"\nPorcentaje de Churn:\n{df['Churn'].value_counts(normalize=True).round(4) * 100}")

# ---------------------------------------------------------------------------
# 2. ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
print("=" * 70)

# Conteo de valores nulos por columna
print("\nValores nulos por columna:")
print(df.isnull().sum())

# Visualización de valores nulos
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Mapa de valores faltantes - Telco Churn")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# 3. TRATAMIENTO DE VALORES FALTANTES
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. TRATAMIENTO DE VALORES FALTANTES")
print("=" * 70)

# En este dataset, TotalCharges puede venir como cadena con espacios vacíos.
# Se convierte a numérico forzando errores a NaN y luego se imputa con la mediana.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

nulos_totalcharges = df["TotalCharges"].isnull().sum()
print(f"\nValores nulos detectados en 'TotalCharges' tras conversión: {nulos_totalcharges}")

mediana_totalcharges = df["TotalCharges"].median()
df["TotalCharges"] = df["TotalCharges"].fillna(mediana_totalcharges)
print(f"Valores nulos imputados con la mediana ({mediana_totalcharges:.2f})")

print("\nValores nulos por columna tras imputación:")
print(df.isnull().sum())

# Visualización posterior a la limpieza de nulos
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Mapa de valores faltantes tras imputación")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# 4. ELIMINACIÓN DE COLUMNAS IRRELEVANTES
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. ELIMINACIÓN DE COLUMNAS IRRELEVANTES")
print("=" * 70)

# customerID es un identificador único, no aporta valor predictivo.
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])
    print("Columna 'customerID' eliminada (identificador sin valor predictivo).")

print(f"\nColumnas tras la limpieza ({df.shape[1]}):")
print(df.columns.tolist())

# ---------------------------------------------------------------------------
# 5. CODIFICACIÓN DE VARIABLES CATEGÓRICAS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. CODIFICACIÓN DE VARIABLES CATEGÓRICAS")
print("=" * 70)

# Variable objetivo binaria: Churn (Yes -> 1, No -> 0)
le_churn = LabelEncoder()
df["Churn"] = le_churn.fit_transform(df["Churn"])
print("Variable objetivo 'Churn' codificada: Yes=1, No=0")

# Identificar columnas categóricas (objeto) excluyendo el objetivo ya codificado
columnas_categoricas = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\nColumnas categóricas a codificar con One-Hot Encoding: {columnas_categoricas}")

# One-Hot Encoding para variables categóricas nominales (drop_first para evitar multicolinealidad)
df = pd.get_dummies(df, columns=columnas_categoricas, drop_first=True)

print(f"\nDimensiones tras codificación: {df.shape[0]} filas x {df.shape[1]} columnas")
print("\nPrimeras filas del dataset codificado:")
print(df.head())

# ---------------------------------------------------------------------------
# 6. DIVISIÓN EN TRAIN / TEST ESTRATIFICADA
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. DIVISIÓN EN TRAIN / TEST ESTRATIFICADA")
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

# ---------------------------------------------------------------------------
# 7. ESTANDARIZACIÓN DE VARIABLES NUMÉRICAS (StandardScaler)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("7. ESTANDARIZACIÓN DE VARIABLES NUMÉRICAS")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convertir de nuevo a DataFrame para conservar nombres de columnas
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print("Variables numéricas estandarizadas (media=0, desv.=1).")

# ---------------------------------------------------------------------------
# 8. GUARDADO DE DATASETS PREPROCESADOS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("8. GUARDADO DE DATASETS PREPROCESADOS")
print("=" * 70)

X_train_scaled.to_csv("X_train.csv", index=False)
X_test_scaled.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
df.to_csv("Telco_Customer_Churn_preprocesado.csv", index=False)

print("Archivos guardados:")
print("  - X_train.csv")
print("  - X_test.csv")
print("  - y_train.csv")
print("  - y_test.csv")
print("  - Telco_Customer_Churn_preprocesado.csv")

print("\nPreprocesamiento completado exitosamente.")
