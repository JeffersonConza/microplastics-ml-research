import sys
from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

import config

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# Modelos clásicos
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

import matplotlib.pyplot as plt
import seaborn as sns
import joblib


# ---------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------
def load_preprocessed_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Carga el CSV preprocesado de Fase 2:
    - processed_spectra_preprocessed.csv

    Returns
    -------
    X : np.ndarray
        Matriz de espectros (n_samples, n_features)
    y : np.ndarray
        Etiquetas de clase (string: fiber/film/fragment)
    spectrum_ids : np.ndarray
        IDs de espectro
    """
    csv_path = config.PROCESSED_DATA_PATH / "processed_spectra_preprocessed.csv"
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c.startswith("wave_")]
    X = df[feature_cols].values
    y = df["category"].values
    spectrum_ids = df["spectrum_id"].values

    return X, y, spectrum_ids


# ---------------------------------------------------------
# Definición de modelos
# ---------------------------------------------------------
def build_models(random_state: int = 42) -> Dict[str, Any]:
    """
    Define un conjunto de modelos base para comparar.

    Todos están pensados para:
    - dataset pequeño (n=68)
    - alta dimensionalidad (450 features)
    - desbalance fuerte en la clase 'fragment'
    """

    models: Dict[str, Any] = {}

    # 1) Random Forest
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=random_state,
        class_weight="balanced_subsample",
    )

    # 2) SVM RBF con pipeline de escalado
    models["SVM_RBF"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=5.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    # 3) Logistic Regression (multiclase)
    models["LogReg"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    multi_class="multinomial",
                    solver="lbfgs",
                    max_iter=500,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    # 4) Linear SVM (kernel lineal)
    models["LinearSVM"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "lin_svc",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    random_state=random_state,
                    dual="auto",  # para sklearn >=1.5
                    max_iter=5000,  # para evitar ConvergenceWarning
                ),
            ),
        ]
    )

    # 5) RidgeClassifier (regresión de cresta para clasificación)
    models["Ridge"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "ridge",
                RidgeClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    # 6) Linear Discriminant Analysis (LDA)
    models["LDA"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )

    # 7) K-Nearest Neighbors (KNN)
    # Usamos pocos vecinos y pesos por distancia
    models["KNN"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=3,
                    weights="distance",
                    metric="minkowski",
                    p=2,
                ),
            ),
        ]
    )

    # 8) Gaussian Naive Bayes
    models["GaussianNB"] = GaussianNB()

    # 9) Gradient Boosting
    models["GradBoost"] = GradientBoostingClassifier(
        random_state=random_state,
    )

    return models


# ---------------------------------------------------------
# Evaluación individual de modelos
# ---------------------------------------------------------
def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    class_names,
    model_name: str,
    save_fig: bool = True,
) -> Dict[str, Any]:
    """
    Entrena un modelo, evalúa en el test set y genera:
    - accuracy
    - classification_report
    - confusion_matrix (y heatmap guardado en reports/figures)
    """
    # Entrenar
    model.fit(X_train, y_train)

    # Predicciones
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, digits=3)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n====== {model_name} ======")
    print(f"Accuracy test: {acc:.3f}")
    print("\nClassification report:")
    print(report)
    print("Confusion matrix:")
    print(cm)

    # Plot matriz de confusión
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix – {model_name}")
    plt.tight_layout()

    if save_fig:
        figures_dir = PROJECT_ROOT / "reports" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig_path = figures_dir / f"cm_{model_name}.png"
        plt.savefig(fig_path, dpi=200)
        print(f"✅ Matriz de confusión guardada en: {fig_path}")

    plt.close(fig)

    return {
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm,
    }


# ---------------------------------------------------------
# Validación cruzada estratificada
# ---------------------------------------------------------
def cross_validate_model(model, X, y, model_name: str = "") -> float:
    """
    Realiza una validación cruzada estratificada simple y devuelve el accuracy medio.

    IMPORTANTE:
    K (n_splits) no puede ser mayor al número mínimo de muestras por clase.
    """
    class_counts = np.bincount(y)
    min_class = class_counts.min()

    # Usamos hasta 5 folds pero limitado por la clase minoritaria
    n_splits = int(min(5, min_class))
    if n_splits < 2:
        print(f"[CV] Advertencia: n_splits={n_splits} < 2, se omite CV para {model_name}")
        return np.nan

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy")

    print(f"\n[CV] {model_name} – {n_splits}-fold stratified accuracy:")
    print(f"  Scores: {np.round(scores, 3)}")
    print(f"  Mean: {scores.mean():.3f} ± {scores.std():.3f}")

    return float(scores.mean())


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    print("🚀 FASE 3 – Entrenamiento de modelos de clasificación (tipo de partícula)")
    print("=" * 70)

    # 1) Cargar datos preprocesados
    X, y_str, spectrum_ids = load_preprocessed_data()
    print(f"X shape: {X.shape}")
    print(f"y shape: {y_str.shape}")
    print("Clases:", np.unique(y_str))

    # 2) Codificar etiquetas a enteros
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    class_names = list(le.classes_)
    print("Mapping etiquetas:")
    for i, c in enumerate(class_names):
        print(f"  {i} -> {c}")

    # 3) Train/test split estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    print(f"\nSplit train/test con test_size={config.TEST_SIZE}")
    print(f"  Train: {X_train.shape[0]} muestras")
    print(f"  Test:  {X_test.shape[0]} muestras")

    # 4) Definir modelos
    models = build_models(random_state=config.RANDOM_STATE)

    results: Dict[str, Dict[str, Any]] = {}
    cv_scores: Dict[str, float] = {}

    # 5) Entrenar y evaluar cada modelo
    for name, model in models.items():
        # Cross-validation usando todo el dataset
        cv_mean = cross_validate_model(model, X, y, model_name=name)
        cv_scores[name] = cv_mean

        # Evaluación con train/test split
        res = evaluate_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            class_names=class_names,
            model_name=name,
        )
        results[name] = res

    # 6) Seleccionar mejor modelo según CV (ignorando NaNs)
    valid_cv_scores = {k: v for k, v in cv_scores.items() if not np.isnan(v)}
    if valid_cv_scores:
        best_model_name = max(valid_cv_scores, key=valid_cv_scores.get)
    else:
        # Fallback: mejor accuracy en test
        best_model_name = max(results, key=lambda k: results[k]["accuracy"])

    best_model = models[best_model_name]
    best_cv = cv_scores[best_model_name]

    print("\n====================")
    print("🏆 MEJOR MODELO:")
    print(f"  Nombre: {best_model_name}")
    print(f"  Accuracy CV medio (si disponible): {best_cv}")

    # 7) Reentrenar el mejor modelo con TODO el dataset y guardarlo
    best_model.fit(X, y)
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"best_model_{best_model_name}.joblib"
    joblib.dump(
        {
            "model": best_model,
            "label_encoder": le,
            "class_names": class_names,
            "config": {
                "TEST_SIZE": config.TEST_SIZE,
                "RANDOM_STATE": config.RANDOM_STATE,
            },
        },
        model_path,
    )

    print(f"✅ Mejor modelo guardado en: {model_path}")

    # 8) Guardar resumen de métricas en un archivo de texto
    metrics_dir = PROJECT_ROOT / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "model_results.txt"

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Resultados FASE 3 – Model Training (versión extendida)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"X shape: {X.shape}\n")
        f.write(f"Clases: {class_names}\n\n")

        for name in results:
            f.write(f"=== {name} ===\n")
            f.write(f"CV mean accuracy: {cv_scores[name]}\n")
            f.write(f"Test accuracy: {results[name]['accuracy']}\n")
            f.write("\nClassification report:\n")
            f.write(results[name]["report"])
            f.write("\n\n")

        f.write("\nMejor modelo: " + best_model_name + "\n")

    print(f"✅ Resumen de métricas guardado en: {metrics_path}")


if __name__ == "__main__":
    main()
