import os
from pathlib import Path
import numpy as np

# Ruta raíz del proyecto (este archivo está en la raíz)
PROJECT_ROOT = Path(__file__).parent

# Paths de datos
DATA_PATH = PROJECT_ROOT / "data"
RAW_ROOT_PATH = DATA_PATH / "raw"

# OJO: aquí asumimos que descomprimiste la carpeta exacta de Zenodo
# dentro de data/raw/
RUSANDA_ROOT = RAW_ROOT_PATH / "ATR-FTIR spectra_Rusanda sample"

RAW_DATA_PATH = RUSANDA_ROOT                # raíz específica Rusanda
PROCESSED_DATA_PATH = DATA_PATH / "processed"
PREPROCESSED_DATA_PATH = PROCESSED_DATA_PATH  # por ahora usamos la misma carpeta
REPORTS_PATH = PROJECT_ROOT / "reports"
MODELS_PATH = PROJECT_ROOT / "models"

# Crear directorios si no existen
for path in [DATA_PATH, RAW_ROOT_PATH, PROCESSED_DATA_PATH, REPORTS_PATH, MODELS_PATH]:
    path.mkdir(parents=True, exist_ok=True)

# Configuración de espectros FTIR
WAVENUMBER_RANGE = (400, 4000)  # Rango típico ATR-FTIR
COMMON_WAVENUMBERS = np.linspace(400, 4000, 1800)  # Grid estandarizado

# Categorías de microplásticos (por tipo de partícula)
CATEGORIES = {
    "fiber": 0,
    "film": 1,
    "fragment": 2,
}
CATEGORY_NAMES = {v: k for k, v in CATEGORIES.items()}

# Configuración ML (para fases siguientes)
RANDOM_STATE = 42
TEST_SIZE = 0.3
CV_FOLDS = 5

# Regiones espectrales características (cm⁻¹)
SPECTRAL_REGIONS = {
    "C-H_stretch": (2800, 3000),      # Poliolefinas (PE, PP)
    "C=O_stretch": (1650, 1750),      # Poliésteres, PET, acrílicos
    "C-O_stretch": (1000, 1300),      # PET, celulósicos
    "fingerprint": (600, 1500),       # Región huella digital
    "aromatic_C-H": (700, 900),       # PS
    "amide_bands": (1500, 1700),      # Poliamidas (Nylon)
    "OH_NH_stretch": (3200, 3600),    # Celulósicos, proteínas
}

print("✅ Configuración cargada correctamente")
