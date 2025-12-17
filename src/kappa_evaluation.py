import sys
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    cohen_kappa_score,
    classification_report,
    accuracy_score,
)

import config


def load_preprocessed_data() -> Tuple[np.ndarray, np.ndarray]:
    """
    Carga los datos preprocesados de Fase 2 para tipo de partícula.

    Returns
    -------
    X : np.ndarray  (n_samples, n_features)
    y : np.ndarray  (n_samples,) etiquetas string: fiber/film/fragment
    """
    csv_path = config.PROCESSED_DATA_PATH / "processed_spectra_preprocessed.csv"
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c.startswith("wave_")]
    X = df[feature_cols].values
    y = df["category"].values

    return X, y


def load_best_model(model_name: str = "LinearSVM"):
    """
    Carga el mejor modelo guardado en models/best_model_<model_name>.joblib

    El archivo fue creado en Fase 3 (run_training.py) y contiene:
        - model
        - label_encoder
        - class_names
        - config
    """
    models_dir = PROJECT_ROOT / "models"
    model_path = models_dir / f"best_model_{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {model_path}")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    class_names = bundle["class_names"]

    return model, label_encoder, class_names


def evaluate_kappa_for_particle_type():
    """
    FASE 4.3.2 – Calcula Cohen's kappa entre:

      - Etiquetas verdaderas (fiber/film/fragment)
      - Predicciones del mejor modelo (LinearSVM)

    Usa el mismo split train/test que en Fase 3:
      test_size = config.TEST_SIZE, random_state = config.RANDOM_STATE

    Genera:
      - cohens_kappa_particle_type.txt
      - cm_particle_type_kappa.png
    """
    print("🚀 FASE 4.3.2 – Métrica de concordancia (Cohen's κ)")
    print("=" * 70)

    # 1) Cargar datos y modelo
    X, y_str = load_preprocessed_data()
    model, label_encoder, class_names = load_best_model("LinearSVM")

    # Codificar etiquetas a enteros para el modelo
    y = label_encoder.transform(y_str)

    # 2) Hacer el mismo split que en Fase 3
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    print(f"Total muestras: {X.shape[0]}")
    print(f"Train: {X_train.shape[0]} – Test: {X_test.shape[0]}")

    # 3) Predecir sobre el test set
    y_pred = model.predict(X_test)

    # 4) Calcular métricas
    acc = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    report = classification_report(
        y_test, y_pred, target_names=class_names, digits=3
    )

    print("\n📊 Resultados en conjunto de prueba:")
    print(f"  - Accuracy: {acc:.3f}")
    print(f"  - Cohen's κ: {kappa:.3f}")
    print("\nClassification report:")
    print(report)
    print("Confusion matrix:")
    print(cm)

    # 5) Guardar matriz de confusión como figura
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Matriz de confusión – Tipo de partícula (LinearSVM)")
    plt.tight_layout()

    cm_path = figures_dir / "cm_particle_type_kappa.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"✅ Matriz de confusión guardada en: {cm_path}")

    # 6) Guardar resumen de κ en un TXT
    interp_dir = PROJECT_ROOT / "reports" / "interpretability"
    interp_dir.mkdir(parents=True, exist_ok=True)

    txt_path = interp_dir / "cohens_kappa_particle_type.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("FASE 4.3.2 – Cohen's kappa para tipo de partícula\n")
        f.write("=" * 60 + "\n\n")
        f.write(
            "Definición de la métrica:\n"
            "  κ = (p_o - p_e) / (1 - p_e)\n\n"
            "donde:\n"
            "  p_o = proporción de acuerdo observado\n"
            "  p_e = proporción de acuerdo esperado por azar\n\n"
        )
        f.write(f"Accuracy (test): {acc:.4f}\n")
        f.write(f"Cohen's κ: {kappa:.4f}\n\n")
        f.write("Matriz de confusión (orden de clases: " + ", ".join(class_names) + ")\n")
        f.write(str(cm) + "\n\n")
        f.write("Classification report:\n")
        f.write(report)

    print(f"✅ Resumen de κ guardado en: {txt_path}")


if __name__ == "__main__":
    evaluate_kappa_for_particle_type()
