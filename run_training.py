#!/usr/bin/env python3
"""
Script rápido para ejecutar FASE 3 (entrenamiento de modelos).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT / "src"))

from model_training import main

if __name__ == "__main__":
    print("🚀 Ejecutando FASE 3 – Model Training")
    print("=" * 60)
    main()
