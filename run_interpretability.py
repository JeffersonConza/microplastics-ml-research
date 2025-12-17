#!/usr/bin/env python3
"""
Script rápido para ejecutar FASE 4 (interpretabilidad).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT / "src"))

from interpretability import run_interpretability_pipeline

if __name__ == "__main__":
    print("🚀 Ejecutando FASE 4 – Interpretabilidad (RidgeClassifier)")
    print("=" * 60)
    run_interpretability_pipeline()
