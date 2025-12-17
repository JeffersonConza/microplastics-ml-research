import numpy as np
from scipy.signal import savgol_filter
from dataclasses import dataclass
from typing import Tuple, Optional, Literal

import config


@dataclass
class PreprocessingConfig:
    """
    Configuración para el preprocesamiento de espectros FTIR.
    """

    # Región espectral a conservar (por defecto fingerprint si no se indica)
    crop_region: Optional[Tuple[float, float]] = None  # e.g. (600, 1500)

    # Flags de pasos
    do_baseline: bool = True
    do_smoothing: bool = True
    do_normalization: bool = True

    # Parámetros AsLS baseline
    # AsLS resuelve:  min_z  Σ w_i (y_i - z_i)^2 + λ Σ (Δ² z_j)^2
    asls_lambda: float = 1e5
    asls_p: float = 0.001
    asls_niter: int = 10

    # Parámetros Savitzky–Golay
    sg_window: int = 15       # debe ser impar
    sg_polyorder: int = 3

    # Método de normalización
    # - "vector": x_i / ||x||
    # - "minmax": (x - min) / (max - min)
    # - "max": x_i / max|x|
    norm_method: Literal["vector", "minmax", "max"] = "vector"


class FTIRPreprocessor:
    """
    Pipeline de preprocesamiento para espectros FTIR:
    1. Recorte de región espectral
    2. Corrección de línea base (AsLS)
    3. Suavizado (Savitzky–Golay)
    4. Normalización
    """

    def __init__(self, wavenumbers: np.ndarray, config_pp: Optional[PreprocessingConfig] = None):
        self.original_wavenumbers = wavenumbers
        self.config = config_pp or PreprocessingConfig()

        # Si no se especifica región, usamos el rango completo
        if self.config.crop_region is None:
            self.config.crop_region = (
                float(self.original_wavenumbers.min()),
                float(self.original_wavenumbers.max()),
            )

        wl_min, wl_max = self.config.crop_region

        mask = (self.original_wavenumbers >= wl_min) & (self.original_wavenumbers <= wl_max)
        self.crop_mask = mask
        self.cropped_wavenumbers = self.original_wavenumbers[self.crop_mask]

    # ---------------------------------------------------------------
    # Paso 0: recorte de región espectral
    # ---------------------------------------------------------------
    def crop_region(self, spectra: np.ndarray) -> np.ndarray:
        """
        Recorta los espectros a la región definida en config.crop_region.
        """
        return spectra[:, self.crop_mask]

    # ---------------------------------------------------------------
    # Paso 1: baseline correction (AsLS)
    # ---------------------------------------------------------------
    def _asls_baseline(self, y: np.ndarray, lam: float, p: float, niter: int) -> np.ndarray:
        """
        Asymmetric Least Squares (AsLS) para una sola señal.

        Resuelve algo del estilo:
        \\[
        \min_z \sum_i w_i (y_i - z_i)^2 + \lambda \sum_j (\Delta^2 z_j)^2
        \\]
        donde los pesos w dependen de si y está por encima o por debajo de z.
        """
        L = len(y)
        # Matriz de segunda derivada discreta
        D = np.diff(np.eye(L), 2, axis=0)
        DTD = lam * (D.T @ D)
        w = np.ones(L)

        for _ in range(niter):
            W = np.diag(w)
            Z = W + DTD
            z = np.linalg.solve(Z, w * y)
            # Actualizar pesos (asimetría)
            w = p * (y > z) + (1.0 - p) * (y < z)

        return z

    def baseline_correction(self, spectra: np.ndarray) -> np.ndarray:
        """
        Aplica AsLS a cada espectro de la matriz.
        """
        lam = self.config.asls_lambda
        p = self.config.asls_p
        niter = self.config.asls_niter

        corrected = np.empty_like(spectra)
        for i, s in enumerate(spectra):
            baseline = self._asls_baseline(s, lam=lam, p=p, niter=niter)
            corrected[i, :] = s - baseline
        return corrected

    # ---------------------------------------------------------------
    # Paso 2: suavizado Savitzky–Golay
    # ---------------------------------------------------------------
    def smoothing(self, spectra: np.ndarray) -> np.ndarray:
        """
        Suaviza cada espectro con Savitzky–Golay.
        """
        window = self.config.sg_window
        poly = self.config.sg_polyorder

        # Ajustar ventana si es mayor que el número de puntos o no es impar
        if window >= spectra.shape[1]:
            window = spectra.shape[1] - 1 if spectra.shape[1] % 2 == 0 else spectra.shape[1]
        if window % 2 == 0:
            window += 1

        smoothed = savgol_filter(spectra, window_length=window, polyorder=poly, axis=1)
        return smoothed

    # ---------------------------------------------------------------
    # Paso 3: normalización
    # ---------------------------------------------------------------
    def normalize(self, spectra: np.ndarray) -> np.ndarray:
        X = spectra.astype(float).copy()
        method = self.config.norm_method

        if method == "vector":
            # Normalización L2: x_norm = x / ||x||
            norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
            X /= norms
        elif method == "minmax":
            mins = X.min(axis=1, keepdims=True)
            maxs = X.max(axis=1, keepdims=True)
            X = (X - mins) / (maxs - mins + 1e-12)
        elif method == "max":
            maxs = np.max(np.abs(X), axis=1, keepdims=True) + 1e-12
            X /= maxs
        else:
            raise ValueError(f"Método de normalización no soportado: {method}")

        return X

    # ---------------------------------------------------------------
    # Pipeline completo
    # ---------------------------------------------------------------
    def transform(self, spectra: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aplica el pipeline completo:

        1. Recorte de región espectral
        2. Baseline correction (opcional)
        3. Suavizado (opcional)
        4. Normalización (opcional)

        Returns
        -------
        spectra_proc : np.ndarray
            Espectros preprocesados.
        wavenumbers_proc : np.ndarray
            Wavenumbers correspondientes (cropped).
        """
        X = self.crop_region(spectra)

        if self.config.do_baseline:
            X = self.baseline_correction(X)

        if self.config.do_smoothing:
            X = self.smoothing(X)

        if self.config.do_normalization:
            X = self.normalize(X)

        return X, self.cropped_wavenumbers


def compute_snr(mean: float, std: float) -> float:
    """
    Relación señal/ruido simple: SNR = μ / σ
    (el mismo proxy que usaste en Fase 1).
    """
    return float(mean) / (float(std) + 1e-12)
