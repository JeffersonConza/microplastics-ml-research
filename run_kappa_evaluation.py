#!/usr/bin/env python3
"""
Script de ejecución rápida para FASE 4.3.2
(Cálculo de Cohen's κ para tipo de partícula).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT / "src"))

from kappa_evaluation import evaluate_kappa_for_particle_type

if __name__ == "__main__":
    print("🚀 Ejecutando FASE 4.3.2 – Cohen's κ (tipo de partícula)")
    print("=" * 60)
    evaluate_kappa_for_particle_type()
