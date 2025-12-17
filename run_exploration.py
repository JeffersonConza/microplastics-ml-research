#!/usr/bin/env python3
"""
Script de ejecución rápida para Fase 1
"""

import sys
from pathlib import Path

# Agregar src al path
src_path = Path(__file__).parent / "src"
sys.path.append(str(src_path))

from data_loader import test_data_loader


if __name__ == "__main__":
    print("🚀 EJECUTANDO FASE 1: SETUP Y EXPLORACIÓN")
    print("=" * 50)

    try:
        results = test_data_loader()
        if results:
            spectra, labels, wavenumbers, matches_df = results
            print(f"\n✅ FASE 1 COMPLETADA EXITOSAMENTE")
            print("📊 Resumen:")
            print(f"   - Espectros: {len(spectra)}")
            print(f"   - Categorías: {set(labels)}")
            print(f"   - Matches: {len(matches_df) if matches_df is not None else 0}")
        else:
            print("❌ Error en la carga de datos")
    except Exception as e:
        print(f"❌ Error durante la ejecución: {e}")
        import traceback

        traceback.print_exc()
