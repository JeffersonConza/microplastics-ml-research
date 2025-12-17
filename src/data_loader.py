import pandas as pd
import numpy as np
from pathlib import Path
import config
from typing import List, Tuple, Dict, Optional
import warnings

warnings.filterwarnings("ignore")


class FTIRDataLoader:
    """Cargador especializado para dataset Rusanda FTIR"""

    def __init__(self, data_path: Path = config.RAW_DATA_PATH):
        # data_path debe apuntar a: .../ATR-FTIR spectra_Rusanda sample
        self.data_path = data_path
        self.processed_path = data_path / "Processed FTIR spectra with OpenSpecy_Rusanda sample"
        self.raw_path = data_path / "Raw FTIR spectra_Rusanda sample"
        self.matches_path = data_path / "OpenSpecy_Rusanda sample library matches"

    # ------------------------------------------------------------------
    # Espectros procesados
    # ------------------------------------------------------------------
    def load_processed_spectra(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Carga todos los espectros procesados y sus etiquetas.
        Returns
        -------
        spectra : np.ndarray (n_samples, n_wavenumbers)
        labels : np.ndarray (n_samples,)
        wavenumbers : np.ndarray (n_wavenumbers,)
        """
        print("📁 Cargando espectros procesados...")
        spectra_list: List[np.ndarray] = []
        labels_list: List[str] = []

        # Cargar por categoría
        categories_data = {
            "fiber": ("Fibers", "BLATO TOPLICE_fiber_*_processed.csv"),
            "film": ("Films", "BLATO TOPLICE_film_*_processed.csv"),
            "fragment": ("Fragments", "BLATO TOPLICE_fragment_*_processed.csv"),
        }

        for category, (folder, pattern) in categories_data.items():
            category_path = self.processed_path / folder
            if category_path.exists():
                files = list(category_path.glob(pattern))
                print(f"   📂 {category}: {len(files)} archivos encontrados")

                for file_path in files:
                    spectrum, wavenumbers = self._load_single_spectrum(file_path)
                    if spectrum is not None:
                        spectra_list.append(spectrum)
                        labels_list.append(category)
            else:
                print(f"⚠️  Carpeta no encontrada: {category_path}")

        if not spectra_list:
            raise ValueError("❌ No se pudieron cargar espectros. Verifica la estructura de carpetas.")

        print(f"✅ Cargados {len(spectra_list)} espectros procesados")
        return np.array(spectra_list), np.array(labels_list), config.COMMON_WAVENUMBERS

    # ------------------------------------------------------------------
    # Espectros raw (opcional, para comparación)
    # ------------------------------------------------------------------
    def load_raw_spectra(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Carga espectros raw para comparación.
        """
        print("📁 Cargando espectros raw...")
        spectra_list: List[np.ndarray] = []
        labels_list: List[str] = []

        # Mapeo de carpetas raw a categorías (ajustado a estructura Rusanda)
        raw_folders = {
            "Fibre_1-25": "fiber",
            "Film_1-40": "film",
            "Fragment_1-3": "fragment",
        }

        for folder, category in raw_folders.items():
            category_path = self.raw_path / folder
            if category_path.exists():
                files = list(category_path.glob("*.csv"))
                print(f"   📂 {category}: {len(files)} archivos raw encontrados")

                for file_path in files:
                    spectrum, wavenumbers = self._load_single_spectrum(file_path, is_raw=True)
                    if spectrum is not None:
                        spectra_list.append(spectrum)
                        labels_list.append(category)
            else:
                print(f"⚠️  Carpeta raw no encontrada: {category_path}")

        print(f"✅ Cargados {len(spectra_list)} espectros raw")
        return np.array(spectra_list), np.array(labels_list), config.COMMON_WAVENUMBERS

    # ------------------------------------------------------------------
    # Carga de espectro individual
    # ------------------------------------------------------------------
    def _load_single_spectrum(
        self, file_path: Path, is_raw: bool = False
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Carga un solo espectro y lo interpola a rango común."""
        try:
            # Detectar separador ; o ,
            with open(file_path, "r", errors="ignore") as f:
                first_line = f.readline()
                separator = ";" if ";" in first_line else ","

            df = pd.read_csv(file_path, sep=separator)

            # Detectar columnas de wavenumber e intensidad
            wavenumber_col = None
            intensity_col = None

            for col in df.columns:
                col_lower = col.lower()
                if "wavenumber" in col_lower:
                    wavenumber_col = col
                elif "intensity" in col_lower:
                    intensity_col = col

            if wavenumber_col is None or intensity_col is None:
                print(f"⚠️  Columnas no encontradas en {file_path.name}")
                return None, None

            wavenumbers = df[wavenumber_col].values
            intensities = df[intensity_col].values

            # Limpiar datos (remover NaN/inf)
            mask = ~np.isnan(intensities) & ~np.isinf(intensities)
            wavenumbers = wavenumbers[mask]
            intensities = intensities[mask]

            if len(intensities) == 0:
                print(f"⚠️  Espectro vacío en {file_path.name}")
                return None, None

            # Ordenar por wavenumber por si acaso
            sort_idx = np.argsort(wavenumbers)
            wavenumbers = wavenumbers[sort_idx]
            intensities = intensities[sort_idx]

            # Interpolar a rango común
            spectrum_interp = np.interp(
                config.COMMON_WAVENUMBERS,
                wavenumbers,
                intensities,
                left=0,
                right=0,
            )

            return spectrum_interp, config.COMMON_WAVENUMBERS

        except Exception as e:
            print(f"❌ Error cargando {file_path.name}: {e}")
            return None, None

    # ------------------------------------------------------------------
    # Matches de librería
    # ------------------------------------------------------------------
    def load_library_matches(self) -> pd.DataFrame:
        """Carga los resultados de matching con librerías de referencia."""
        print("📚 Cargando matches con librerías...")

        if not self.matches_path.exists():
            print("⚠️  Carpeta de matches no encontrada")
            return pd.DataFrame()

        matches_data = []
        category_map = {"Fibres": "fiber", "Films": "film", "Fragments": "fragment"}

        for category_file, category_name in category_map.items():
            file_path = self.matches_path / f"{category_file} top matches.csv"
            if file_path.exists():
                df = pd.read_csv(file_path)
                df["category"] = category_name
                matches_data.append(df)
                print(f"   ✅ {category_name}: {len(df)} matches")
            else:
                print(f"⚠️  Archivo de matches no encontrado: {file_path.name}")

        if matches_data:
            combined_matches = pd.concat(matches_data, ignore_index=True)
            print(f"📊 Total matches cargados: {len(combined_matches)}")
            return combined_matches
        else:
            print("❌ No se encontraron archivos de matches")
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Resumen dataset
    # ------------------------------------------------------------------
    def get_dataset_summary(self) -> Dict:
        """Genera resumen completo del dataset."""
        spectra, labels, wavenumbers = self.load_processed_spectra()
        matches_df = self.load_library_matches()

        summary = {
            "total_spectra": len(spectra),
            "categories_distribution": dict(pd.Series(labels).value_counts()),
            "spectrum_shape": spectra.shape,
            "wavenumber_range": (float(wavenumbers.min()), float(wavenumbers.max())),
            "total_matches": int(len(matches_df)) if not matches_df.empty else 0,
            "categories_in_matches": matches_df["category"].value_counts().to_dict()
            if not matches_df.empty
            else {},
        }

        return summary


def test_data_loader():
    """Función de prueba completa."""
    print("🧪 INICIANDO PRUEBA DEL CARGADOR DE DATOS")
    print("=" * 50)

    loader = FTIRDataLoader()

    # 1. Probar carga de espectros procesados
    try:
        spectra, labels, wavenumbers = loader.load_processed_spectra()
        print(f"✅ ESPECTROS PROCESADOS: {len(spectra)} cargados exitosamente")
        print(f"   - Forma: {spectra.shape}")
        print(f"   - Distribución: {dict(pd.Series(labels).value_counts())}")
    except Exception as e:
        print(f"❌ Error cargando espectros procesados: {e}")
        return None

    # 2. Probar carga de matches
    matches_df = loader.load_library_matches()
    if not matches_df.empty:
        print(f"✅ MATCHES: {len(matches_df)} registros cargados")
        print(f"   - Columnas: {list(matches_df.columns)}")
    else:
        print("⚠️  No se pudieron cargar matches")

    # 3. Generar resumen
    summary = loader.get_dataset_summary()
    print("\n📊 RESUMEN COMPLETO:")
    for key, value in summary.items():
        print(f"   - {key}: {value}")

    return spectra, labels, wavenumbers, matches_df


if __name__ == "__main__":
    test_data_loader()
