#!/usr/bin/env python3
"""
Ejecuta la FASE 4.2 – Análisis químico por regiones FTIR
a partir de los outputs ya generados en interpretability.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT / "src"))

from chemical_interpretation import run_chemical_analysis, run_library_comparison

if __name__ == "__main__":
    print("🚀 Ejecutando FASE 4.2 + 4.3")
    print("=" * 60)
    run_chemical_analysis()
    run_library_comparison()
