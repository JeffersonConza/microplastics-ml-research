#!/usr/bin/env python3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT / "src"))

from shap_interpretation import run_shap_pipeline

if __name__ == "__main__":
    print("🚀 Ejecutando FASE 4.4 – SHAP")
    print("=" * 60)
    run_shap_pipeline()
