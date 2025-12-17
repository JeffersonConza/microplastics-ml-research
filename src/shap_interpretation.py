import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import config

# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "shap"
CSV_DIR = PROJECT_ROOT / "reports" / "interpretability" / "shap"

FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Utilidades para extraer modelo lineal efectivo
# ============================================================

def load_data_and_model():
    """
    Carga:
      - X, y desde processed_spectra_preprocessed.csv
      - Modelo guardado en best_model_LinearSVM.joblib

    Devuelve:
      X, y_encoded, feature_cols, model_pipeline, class_names,
      wavenumbers_fp
    """
    df = pd.read_csv(config.PROCESSED_DATA_PATH / "processed_spectra_preprocessed.csv")
    feature_cols = [c for c in df.columns if c.startswith("wave_")]

    X = df[feature_cols].values
    y_str = df["category"].values

    bundle = joblib.load(PROJECT_ROOT / "models" / "best_model_LinearSVM.joblib")
    model_pipeline = bundle["model"]
    label_encoder = bundle["label_encoder"]
    class_names = bundle["class_names"]

    y = label_encoder.transform(y_str)

    # Vector de números de onda en fingerprint (600–1500 cm-1)
    fp_low, fp_high = config.SPECTRAL_REGIONS["fingerprint"]
    wavenumbers_fp = np.linspace(fp_low, fp_high, X.shape[1])

    return X, y, feature_cols, model_pipeline, class_names, wavenumbers_fp


def extract_effective_linear_model(pipeline: Pipeline) -> Tuple[np.ndarray, np.ndarray]:
    """
    A partir de un Pipeline (por ejemplo StandardScaler + LinearSVC),
    calcula los coeficientes efectivos en el espacio original de X.

    Para un StandardScaler s y un clasificador lineal con coef_ y intercept_:

        z = (x - mean) / scale
        f(x) = w · z + b  = w · (x - mean)/scale + b
             = (w/scale) · x + [ b - sum( w*mean/scale ) ]

    Por tanto:
        w_eff = w / scale
        b_eff = b - sum( w * mean / scale )

    Devuelve:
      w_eff (n_clases, n_features), b_eff (n_clases,)
    """
    if not isinstance(pipeline, Pipeline):
        # Caso extremo: el modelo NO es pipeline, solo lineal ya en espacio X
        clf = pipeline
        if not hasattr(clf, "coef_"):
            raise ValueError("El modelo no tiene atributo coef_.")
        return clf.coef_.copy(), clf.intercept_.copy()

    # Asumimos un pipeline [scaler, clf] o similar
    # Buscamos el último estimador con coef_
    clf = pipeline.steps[-1][1]
    if not hasattr(clf, "coef_"):
        raise ValueError("El último estimador del pipeline no tiene coef_.")

    # Buscamos scaler (si existe)
    scaler = None
    for name, step in pipeline.steps:
        if hasattr(step, "mean_") and hasattr(step, "scale_"):
            scaler = step
            break

    w = clf.coef_.copy()          # (n_clases, n_features)
    b = clf.intercept_.copy()     # (n_clases,)

    if scaler is None:
        # No hay preprocesamiento lineal, los coef ya están en espacio X
        return w, b

    mean = scaler.mean_
    scale = scaler.scale_

    w_eff = w / scale  # broadcasting por feature
    b_eff = b - np.sum((w * mean) / scale, axis=1)

    return w_eff, b_eff


# ============================================================
# Cálculo de "SHAP lineal" analítico
# ============================================================

def compute_linear_shap():
    """
    FASE 4.4 – Versión analítica de SHAP para modelo lineal.

    Para cada clase k y feature j:

        phi_{k,j}(x) = (x_j - mu_j) * w_{k,j}

    donde mu_j es la media de X_train en la feature j.
    """
    print("🚀 FASE 4.4 – Interpretabilidad tipo SHAP (modelo lineal)")
    print("=" * 70)

    X, y, feature_cols, model_pipeline, class_names, wavenumbers_fp = load_data_and_model()

    # Mismo split que en Fase 3
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    # Media por feature en train
    mu = X_train.mean(axis=0)  # (n_features,)

    # Extraer coeficientes efectivos en espacio X
    w_eff, b_eff = extract_effective_linear_model(model_pipeline)
    # w_eff: (n_clases, n_features)

    n_classes, n_features = w_eff.shape
    n_test = X_test.shape[0]

    # Inicializar array de "SHAP lineal"
    shap_like = np.zeros((n_classes, n_test, n_features))

    # Para cada clase k: phi_{k,j}(x_i) = (x_{i,j} - mu_j) * w_{k,j}
    for k in range(n_classes):
        shap_like[k] = (X_test - mu) * w_eff[k]

    # Guardar en disco para reuso
    np.save(CSV_DIR / "linear_shap_values.npy", shap_like)
    np.save(CSV_DIR / "X_test.npy", X_test)
    np.save(CSV_DIR / "wavenumbers_fp.npy", wavenumbers_fp)

    print("✅ SHAP lineal analítico calculado y guardado.")

    return shap_like, X_test, feature_cols, class_names, wavenumbers_fp


# ============================================================
# Visualizaciones
# ============================================================

def plot_global_importance(shap_like, feature_cols, class_names, wavenumbers_fp):
    """
    Gráfico de barras: importancia global (media de |phi|) por wavenumber, top 20 por clase.
    """
    n_classes = shap_like.shape[0]

    for k in range(n_classes):
        cls = class_names[k]
        mean_abs = np.mean(np.abs(shap_like[k]), axis=0)  # (n_features,)

        # Top 20 features
        idx_sorted = np.argsort(mean_abs)[::-1][:20]
        wn_top = wavenumbers_fp[idx_sorted]
        imp_top = mean_abs[idx_sorted]

        plt.figure(figsize=(10, 5))
        plt.bar(range(len(idx_sorted)), imp_top)
        plt.xticks(range(len(idx_sorted)), [f"{wn:.1f}" for wn in wn_top], rotation=45, ha="right")
        plt.ylabel("Importancia media |φ|")
        plt.xlabel("Número de onda (cm⁻¹)")
        plt.title(f"Importancia global por banda – clase {cls}")
        plt.tight_layout()

        out_path = FIG_DIR / f"linear_shap_global_{cls}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"✅ Guardado: {out_path}")


def plot_sample_waterfall(shap_like, X_test, feature_cols, class_names, wavenumbers_fp, sample_index=0):
    """
    Pseudo-waterfall: para una muestra concreta y cada clase,
    mostramos las 20 bandas con mayor contribución positiva/negativa.
    """
    n_classes = shap_like.shape[0]

    for k in range(n_classes):
        cls = class_names[k]
        phi = shap_like[k, sample_index]  # (n_features,)

        # Ordenar por valor absoluto
        idx_sorted = np.argsort(np.abs(phi))[::-1][:20]
        wn_top = wavenumbers_fp[idx_sorted]
        contrib_top = phi[idx_sorted]

        colors = ["tab:red" if v > 0 else "tab:blue" for v in contrib_top]

        plt.figure(figsize=(10, 6))
        plt.barh(range(len(idx_sorted)), contrib_top, color=colors)
        plt.yticks(range(len(idx_sorted)), [f"{wn:.1f}" for wn in wn_top])
        plt.xlabel(r"$\mathrm{Contribución}\ \varphi\,(x_j - \mu_j)\cdot w_{k,j}$")
        plt.ylabel("Número de onda (cm⁻¹)")
        plt.title(f"Contribuciones por banda – muestra {sample_index}, clase {cls}")
        plt.gca().invert_yaxis()
        plt.tight_layout()

        out_path = FIG_DIR / f"linear_shap_sample{sample_index}_{cls}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"✅ Guardado: {out_path}")


def compute_region_importance(shap_like, wavenumbers_fp):
    """
    Agrega la importancia de |φ| por regiones FTIR definidas en config.SPECTRAL_REGIONS:

        I_R = sum_{j in R} mean_{clases, muestras} |φ_j|
        I_R_norm = I_R / sum_todas mean |φ_j|
    """
    shap_abs_mean = np.mean(np.abs(shap_like), axis=(0, 1))  # (n_features,)

    df = pd.DataFrame({
        "wavenumber": wavenumbers_fp,
        "shap_abs_mean": shap_abs_mean
    })

    total = df["shap_abs_mean"].sum()

    rows = []
    for region_name, (low, high) in config.SPECTRAL_REGIONS.items():
        mask = (df["wavenumber"] >= low) & (df["wavenumber"] <= high)
        if mask.any():
            imp = df.loc[mask, "shap_abs_mean"].sum()
            imp_norm = imp / total if total > 0 else 0.0
            rows.append({
                "region": region_name,
                "low": low,
                "high": high,
                "importance_norm": imp_norm
            })

    region_df = pd.DataFrame(rows)
    out_csv = CSV_DIR / "linear_shap_region_importance.csv"
    region_df.to_csv(out_csv, index=False)
    print(f"✅ Importancia por región (SHAP lineal) guardada en: {out_csv}")

    # Barplot resumen
    plt.figure(figsize=(9, 5))
    plt.bar(region_df["region"], region_df["importance_norm"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Importancia normalizada (∑|φ| por región)")
    plt.title("Importancia por región FTIR (modelo lineal tipo SHAP)")
    plt.tight_layout()

    out_fig = FIG_DIR / "linear_shap_region_importance.png"
    plt.savefig(out_fig, dpi=200)
    plt.close()
    print(f"✅ Figura de importancia por región guardada en: {out_fig}")


# ============================================================
# Pipeline principal
# ============================================================

def run_shap_pipeline():
    shap_like, X_test, feature_cols, class_names, wavenumbers_fp = compute_linear_shap()

    # Importancia global por clase
    plot_global_importance(shap_like, feature_cols, class_names, wavenumbers_fp)

    # Pseudo-waterfall para la primera muestra del test
    plot_sample_waterfall(shap_like, X_test, feature_cols, class_names, wavenumbers_fp, sample_index=0)

    # Importancia por región FTIR (química)
    compute_region_importance(shap_like, wavenumbers_fp)

    print("\n🎉 FASE 4.4 COMPLETADA (versión analítica tipo SHAP para modelo lineal)")


if __name__ == "__main__":
    run_shap_pipeline()
