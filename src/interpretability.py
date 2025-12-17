import sys
from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import config
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score


def load_preprocessed_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Carga el CSV preprocesado de Fase 2:
    - processed_spectra_preprocessed.csv

    Returns
    -------
    X : np.ndarray
        Matriz de espectros (n_samples, n_features)
    y_str : np.ndarray
        Etiquetas (string: fiber/film/fragment)
    spectrum_ids : np.ndarray
        IDs de espectro
    """
    csv_path = config.PROCESSED_DATA_PATH / "processed_spectra_preprocessed.csv"
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c.startswith("wave_")]
    X = df[feature_cols].values
    y_str = df["category"].values
    spectrum_ids = df["spectrum_id"].values

    return X, y_str, spectrum_ids


def train_ridge_interpretability(random_state: int = 42) -> Dict[str, Any]:
    """
    Entrena un RidgeClassifier sobre TODO el dataset para interpretabilidad.
    Devuelve el modelo, el encoder de etiquetas y datos auxiliares.
    """

    X, y_str, spectrum_ids = load_preprocessed_data()

    # Codificar etiquetas
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    class_names = list(le.classes_)

    # Pipeline: escalado + Ridge
    model = Pipeline(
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

    model.fit(X, y)

    # Evaluación rápida (re-entrenado en todo el dataset, solo para info)
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    report = classification_report(y, y_pred, target_names=class_names, digits=3)
    print("🔍 Evaluación interna (Ridge, train=todo el dataset):")
    print(f"Accuracy (train): {acc:.3f}")
    print(report)

    return {
        "model": model,
        "label_encoder": le,
        "class_names": class_names,
        "X": X,
        "y": y,
        "y_str": y_str,
        "spectrum_ids": spectrum_ids,
    }


def extract_ridge_coefficients(ridge_pipeline: Pipeline, class_names: list[str]) -> pd.DataFrame:
    """
    Extrae coeficientes de RidgeClassifier del pipeline (después del escalado),
    y los asocia con los wavenumbers.

    Returns
    -------
    coeff_df : DataFrame con columnas:
        - wavenumber
        - coef_<class> para cada clase
        - coef_abs_max: importancia global (max |coef_k| sobre clases)
    """
    # El estimador final es RidgeClassifier
    ridge_clf = ridge_pipeline.named_steps["ridge"]
    coefs = ridge_clf.coef_  # shape: (n_classes, n_features)

    # Wavenumbers correspondientes
    wavenumbers = config.COMMON_WAVENUMBERS
    # Pero recordemos que en Fase 2 recortamos a la región fingerprint
    # X tiene shape (n_samples, 450), y wavenumbers_recortados son:
    # los mismos que usamos en preprocessing: (600-1500)
    # Asumimos consistencia: primera dimensión de coef coincide con longitud de fingerprint
    if coefs.shape[1] != len(config.COMMON_WAVENUMBERS):
        # En Fase 2 usamos región fingerprint -> volvemos a reconstruir aquí:
        # Los wavenumbers recortados deben coincidir con la longitud de los coeficientes
        full_wn = config.COMMON_WAVENUMBERS
        # Buscamos índice de fingerprint
        fp_start, fp_end = config.SPECTRAL_REGIONS["fingerprint"]
        mask = (full_wn >= fp_start) & (full_wn <= fp_end)
        wavenumbers = full_wn[mask]

    # Crear DataFrame
    data = {"wavenumber": wavenumbers}

    for i, cls in enumerate(class_names):
        data[f"coef_{cls}"] = coefs[i, :]

    coeff_df = pd.DataFrame(data)

    # Importancia global: máximo valor absoluto entre clases para cada wavenumber
    coef_cols = [c for c in coeff_df.columns if c.startswith("coef_")]
    coeff_df["coef_abs_max"] = coeff_df[coef_cols].abs().max(axis=1)

    return coeff_df


def plot_coefficients(coeff_df: pd.DataFrame, class_names: list[str]):
    """
    Genera gráficos de:
    - Importancia global (coef_abs_max vs wavenumber)
    - Coeficientes por clase

    Guarda figuras en reports/figures.
    """

    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1) Importancia global
    plt.figure(figsize=(10, 4))
    plt.plot(coeff_df["wavenumber"], coeff_df["coef_abs_max"], linewidth=1.2)
    plt.xlabel("Número de onda (cm⁻¹)")
    plt.ylabel("|coeficiente| máximo")
    plt.title("Importancia global por número de onda (RidgeClassifier)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_path_global = figures_dir / "ridge_coeff_global.png"
    plt.savefig(fig_path_global, dpi=200)
    print(f"✅ Figura guardada: {fig_path_global}")
    plt.close()

    # 2) Coeficientes por clase
    plt.figure(figsize=(10, 6))
    for cls in class_names:
        plt.plot(
            coeff_df["wavenumber"],
            coeff_df[f"coef_{cls}"],
            linewidth=1,
            label=cls,
        )
    plt.xlabel("Número de onda (cm⁻¹)")
    plt.ylabel("Coeficiente")
    plt.title("Coeficientes por clase – RidgeClassifier")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_path_classes = figures_dir / "ridge_coeff_by_class.png"
    plt.savefig(fig_path_classes, dpi=200)
    print(f"✅ Figura guardada: {fig_path_classes}")
    plt.close()


def top_wavenumbers_by_class(coeff_df: pd.DataFrame, class_names: list[str], top_n: int = 10) -> Dict[str, pd.DataFrame]:
    """
    Devuelve, para cada clase, los top_n wavenumbers con mayor |coeficiente|.

    Returns
    -------
    dict: { class_name: DataFrame[wavenumber, coef, coef_abs] }
    """
    results = {}
    for cls in class_names:
        col = f"coef_{cls}"
        tmp = coeff_df[["wavenumber", col]].copy()
        tmp["coef_abs"] = tmp[col].abs()
        tmp_sorted = tmp.sort_values("coef_abs", ascending=False).head(top_n)
        results[cls] = tmp_sorted
    return results


def save_top_wavenumbers(top_dict: Dict[str, pd.DataFrame]):
    """
    Guarda los top wavenumbers importantes por clase en CSV.
    """

    out_dir = PROJECT_ROOT / "reports" / "interpretability"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls, df_cls in top_dict.items():
        out_path = out_dir / f"top_wavenumbers_{cls}.csv"
        df_cls.to_csv(out_path, index=False)
        print(f"✅ Top wavenumbers para {cls} guardados en: {out_path}")


def run_interpretability_pipeline():
    """
    Ejecuta pipeline completo de interpretabilidad:
    1. Entrenar RidgeClassifier en todo el dataset
    2. Extraer coeficientes y asociarlos a wavenumbers
    3. Graficar importancia global y coeficientes por clase
    4. Guardar top wavenumbers por clase
    """
    print("🚀 FASE 4 – Interpretabilidad con RidgeClassifier")
    print("=" * 70)

    res = train_ridge_interpretability(random_state=config.RANDOM_STATE)
    ridge_model = res["model"]
    class_names = res["class_names"]

    coeff_df = extract_ridge_coefficients(ridge_model, class_names=class_names)
    plot_coefficients(coeff_df, class_names=class_names)

    top_dict = top_wavenumbers_by_class(coeff_df, class_names=class_names, top_n=15)
    save_top_wavenumbers(top_dict)

    # Guardar tabla completa de coeficientes
    out_dir = PROJECT_ROOT / "reports" / "interpretability"
    out_dir.mkdir(parents=True, exist_ok=True)
    coeff_path = out_dir / "ridge_coefficients_full.csv"
    coeff_df.to_csv(coeff_path, index=False)
    print(f"✅ Coeficientes completos guardados en: {coeff_path}")


if __name__ == "__main__":
    run_interpretability_pipeline()
