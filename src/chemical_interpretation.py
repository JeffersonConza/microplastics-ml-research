import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import config

# Fase 4.3
from data_loader import FTIRDataLoader

# ---------------------------------------------------------
# Definición de regiones espectrales (químicas)
# ---------------------------------------------------------

# Puedes ajustar los rangos si lo deseas
SPECTRAL_REGIONS_DETAILED: Dict[str, Dict] = {
    "aromatic_CH_oop": {
        "range": (600, 750),
        "description": "C–H fuera de plano en anillos aromáticos (PS, PET aromático)",
    },
    "ring_breathing_PS": {
        "range": (750, 830),
        "description": "Modos de anillo bencénico, poliestireno",
    },
    "CH2_rocking_PE": {
        "range": (720, 740),
        "description": "Balanceo CH₂, típico de PE cristalino",
    },
    "CH_wag_PP_PE": {
        "range": (840, 950),
        "description": "Deformaciones C–H en PP/PE",
    },
    "COC_Polyesters": {
        "range": (1120, 1300),
        "description": "Estiramiento C–O–C (PET, poliésteres)",
    },
    "CH2_bending_PP_PE": {
        "range": (1400, 1500),
        "description": "Flexión CH₂ (PE, PP, otros alifáticos)",
    },
    "fingerprint_other": {
        "range": (600, 1500),
        "description": "Resto de región fingerprint",
    },
}


def load_ridge_coefficients() -> pd.DataFrame:
    """
    Lee ridge_coefficients_full.csv generado en interpretability.py
    """
    coeff_path = PROJECT_ROOT / "reports" / "interpretability" / "ridge_coefficients_full.csv"
    df = pd.read_csv(coeff_path)
    return df


def assign_region(wavenumber: float) -> List[str]:
    """
    Asigna una o más regiones espectrales a un número de onda dado.
    Devuelve lista de claves de SPECTRAL_REGIONS_DETAILED.
    """
    regions = []
    for name, info in SPECTRAL_REGIONS_DETAILED.items():
        lo, hi = info["range"]
        if lo <= wavenumber <= hi:
            regions.append(name)
    # Si no cae en ninguna de las regiones "finas", lo asignamos a fingerprint_other
    if not regions:
        regions.append("fingerprint_other")
    return regions


def compute_region_importance(coeff_df: pd.DataFrame) -> pd.DataFrame:
    """
    A partir de los coeficientes por wavenumber, calcula importancia
    agregada por región y clase.

    Returns
    -------
    DataFrame con columnas:
        - region
        - class
        - importance_sum (suma de |coef|)
        - importance_mean
        - n_points (número de wavenumbers en la región)
    """

    # Derretimos el DF para tener filas (wavenumber, class, coef)
    melt_cols = ["coef_fiber", "coef_film", "coef_fragment"]
    df_long = coeff_df.melt(
        id_vars=["wavenumber"],
        value_vars=melt_cols,
        var_name="class_raw",
        value_name="coef",
    )

    # Asignar nombres de clase limpios
    df_long["class"] = df_long["class_raw"].str.replace("coef_", "", regex=False)

    # Valor absoluto del coeficiente
    df_long["coef_abs"] = df_long["coef"].abs()

    # Asignar región (pueden ser múltiples; duplicamos filas si es el caso)
    rows = []
    for _, row in df_long.iterrows():
        wn = row["wavenumber"]
        regions = assign_region(wn)
        for reg in regions:
            new_row = row.to_dict()
            new_row["region"] = reg
            rows.append(new_row)

    df_expanded = pd.DataFrame(rows)

    # Agregar por región y clase
    grouped = (
        df_expanded.groupby(["region", "class"])
        .agg(
            importance_sum=("coef_abs", "sum"),
            importance_mean=("coef_abs", "mean"),
            n_points=("coef_abs", "count"),
        )
        .reset_index()
    )

    # Añadir descripción
    grouped["description"] = grouped["region"].map(
        lambda r: SPECTRAL_REGIONS_DETAILED[r]["description"]
        if r in SPECTRAL_REGIONS_DETAILED
        else ""
    )

    # Normalizar importancia por clase (para gráficas comparativas)
    grouped["importance_norm"] = grouped.groupby("class")["importance_sum"].transform(
        lambda x: x / x.sum()
    )

    return grouped


def save_region_importance(region_df: pd.DataFrame):
    """
    Guarda tabla de importancia por región en CSV.
    """
    out_dir = PROJECT_ROOT / "reports" / "interpretability"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "ridge_region_importance.csv"
    region_df.to_csv(out_path, index=False)
    print(f"✅ Importancia por región guardada en: {out_path}")


def plot_region_importance(region_df: pd.DataFrame):
    """
    Genera gráficos de barras por clase y región (importancia normalizada).
    """
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Mapa de nombres bonitos de región
    pretty_names = {
        "aromatic_CH_oop": "Aromáticos C–H (600–750)",
        "ring_breathing_PS": "Anillo PS (750–830)",
        "CH2_rocking_PE": "CH₂ rocking PE (720–740)",
        "CH_wag_PP_PE": "C–H wag PP/PE (840–950)",
        "COC_Polyesters": "C–O–C (1120–1300)",
        "CH2_bending_PP_PE": "CH₂ bending (1400–1500)",
        "fingerprint_other": "Fingerprint (resto)",
    }

    df_plot = region_df.copy()
    df_plot["region_nice"] = df_plot["region"].map(pretty_names)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_plot,
        x="region_nice",
        y="importance_norm",
        hue="class",
    )
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Importancia normalizada (∑|coef| por región)")
    plt.xlabel("Región espectral (cm⁻¹)")
    plt.title("Importancia espectral por región y clase (Ridge)")
    plt.tight_layout()

    fig_path = figures_dir / "ridge_region_importance.png"
    plt.savefig(fig_path, dpi=200)
    print(f"✅ Figura de importancia por región guardada en: {fig_path}")
    plt.close()


def run_chemical_analysis():
    """
    Pipeline FASE 4.2:
      1. Leer coeficientes completos
      2. Calcular importancia por región
      3. Guardar CSV
      4. Graficar
    """
    print("🚀 FASE 4.2 – Análisis químico por regiones FTIR")
    print("=" * 70)

    coeff_df = load_ridge_coefficients()
    region_df = compute_region_importance(coeff_df)

    save_region_importance(region_df)
    plot_region_importance(region_df)

    print("\n📊 Resumen rápido (importancia normalizada):")
    for cls in sorted(region_df["class"].unique()):
        sub = region_df[region_df["class"] == cls].sort_values("importance_norm", ascending=False)
        print(f"\nClase: {cls}")
        for _, row in sub.iterrows():
            print(
                f"  - {row['region']} ({row['description']}): "
                f"{row['importance_norm']:.3f}"
            )

# Fase 4.3
def summarize_library_matches() -> pd.DataFrame:
    """
    Usa FTIRDataLoader para cargar los matches de OpenSpecy y
    crear un resumen por categoría de partícula (fiber/film/fragment)
    y polímero identificado (max_cor_class, material_class).
    """
    loader = FTIRDataLoader()
    matches_df = loader.load_library_matches()
    if matches_df.empty:
        print("⚠️ No se pudieron cargar matches de librería")
        return pd.DataFrame()

    # Resumen por categoría y clase espectral (max_cor_class)
    summary = (
        matches_df.groupby(["category", "max_cor_class"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
    )

    # También podemos incluir material_class (plástico vs no plástico)
    if "material_class" in matches_df.columns:
        summary_material = (
            matches_df.groupby(["category", "material_class"])
            .size()
            .reset_index(name="count")
            .sort_values(["category", "count"], ascending=[True, False])
        )
    else:
        summary_material = pd.DataFrame()

    out_dir = PROJECT_ROOT / "reports" / "interpretability"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "library_matches_by_max_cor_class.csv"
    summary.to_csv(summary_path, index=False)
    print(f"✅ Resumen de matches por max_cor_class guardado en: {summary_path}")

    if not summary_material.empty:
        summary_mat_path = out_dir / "library_matches_by_material_class.csv"
        summary_material.to_csv(summary_mat_path, index=False)
        print(f"✅ Resumen de matches por material_class guardado en: {summary_mat_path}")

    return summary


def run_library_comparison():
    """
    Parte de FASE 4.3: genera tablas resumen de librerías
    para compararlas con la importancia espectral del Ridge.
    """
    print("🚀 FASE 4.3 – Comparación con librerías OpenSpecy")
    print("=" * 70)
    summarize_library_matches()


if __name__ == "__main__":
    run_chemical_analysis()
