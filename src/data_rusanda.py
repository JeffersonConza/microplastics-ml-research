from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# --- Rutas base del proyecto y del dataset ---

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUSANDA_ROOT = PROJECT_ROOT / "data" / "raw" / "ATR-FTIR spectra_Rusanda sample"

PROCESSED_DIR = RUSANDA_ROOT / "Processed FTIR spectra with OpenSpecy_Rusanda sample"
RAW_DIR = RUSANDA_ROOT / "Raw FTIR spectra_Rusanda sample"

# Subcarpetas
PROCESSED_FIBERS = PROCESSED_DIR / "Fibers"
PROCESSED_FILMS = PROCESSED_DIR / "Films"
PROCESSED_FRAGMENTS = PROCESSED_DIR / "Fragments"

RAW_FIBERS = RAW_DIR / "Fibre_1-25"
RAW_FILMS = RAW_DIR / "Film_1-40"
RAW_FRAGMENTS = RAW_DIR / "Fragment_1-3"


# --- Funciones auxiliares ---

def list_csv_files(folder: Path):
    """Devuelve una lista ordenada de archivos .csv en una carpeta."""
    return sorted(folder.glob("*.csv"))


def load_spectrum(path: Path, sep: str = ","):
    """
    Carga un espectro FTIR desde un .csv.
    Ajusta `sep` a ';' si tus archivos usan punto y coma.
    """
    df = pd.read_csv(path, sep=sep, header=None, names=["wavenumber", "intensity"])
    return df


def plot_spectrum(df, title: str = ""):
    """Grafica un espectro simple."""
    plt.figure()
    plt.plot(df["wavenumber"], df["intensity"])
    # En FTIR suele ir el número de onda decreciente
    plt.gca().invert_xaxis()
    plt.xlabel("Wavenumber (cm⁻¹)")
    plt.ylabel("Intensity (a.u.)")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Ejemplo: cargar y graficar el primer fiber procesado
    fiber_files = list_csv_files(PROCESSED_FIBERS)
    print(f"Encontrados {len(fiber_files)} espectros de fibras procesadas.")

    if fiber_files:
        first_fiber = fiber_files[0]
        print("Primer archivo:", first_fiber.name)
        spectrum = load_spectrum(first_fiber, sep=",")  # cambia a ';' si fuera necesario
        plot_spectrum(spectrum, title=first_fiber.name)
