# -*- coding: utf-8 -*-
"""
Script principal - Telco Customer Churn
=======================================

Orquesta la ejecución completa del pipeline:
  1. Preprocesamiento (EDA, limpieza, codificación, división, estandarización)
  2. Modelado (5 algoritmos de clasificación binaria + métricas + gráficos)
  3. Visualizaciones adicionales (pairplot, curvas de aprendizaje, umbral de decisión, etc.)

Ejecución:
    python src/main.py
"""

from pathlib import Path

import sys

# Asegurar que se puedan importar los módulos de src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import ejecutar_pipeline as ejecutar_preprocesamiento
from modeling import ejecutar_pipeline as ejecutar_modelado
from visualization import ejecutar_visualizaciones_adicionales


def main() -> None:
    print("=" * 70)
    print("PIPELINE COMPLETO - Telco Customer Churn")
    print("=" * 70)

    # Paso 1: Preprocesamiento
    print("\n>>> PASO 1: Preprocesamiento de datos\n")
    ejecutar_preprocesamiento()

    # Paso 2: Modelado
    print("\n>>> PASO 2: Entrenamiento y evaluación de modelos\n")
    ejecutar_modelado()

    # Paso 3: Visualizaciones adicionales
    print("\n>>> PASO 3: Visualizaciones adicionales\n")
    ejecutar_visualizaciones_adicionales()

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETADO")
    print("=" * 70)
    print("\nSalidas generadas:")
    print("  - data/processed/   : Datasets train/test listos para modelar")
    print("  - models/           : Modelos entrenados serializados (.pkl)")
    print("  - outputs/figures/  : Gráficos (matrices de confusión, ROC, PR, etc.)")
    print("  - logs/             : Logs de ejecución y resultados CSV")
    print("=" * 70)


if __name__ == "__main__":
    main()
