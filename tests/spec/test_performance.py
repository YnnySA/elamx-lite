"""Presupuestos de tiempo para la usabilidad de la herramienta (rúbrica, criterio 3)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core.failure import run_progressive_failure
from core.inverse import InverseDesignConfig, run_inverse_design
from core.presets import get_design_case, get_material_preset, get_validation_case

pytestmark = pytest.mark.performance

MAIN_PY = Path(__file__).resolve().parents[2] / "app" / "main.py"


def test_inverse_design_performance_caso_1() -> None:
    """El caso más costoso de la Tabla 4 debe resolverse en pocos segundos."""
    case = get_design_case(1)
    config = InverseDesignConfig(
        material=get_material_preset(case.material_name),
        N=case.N,
        M=case.M,
        requirements=case.requirements,
    )
    start = time.perf_counter()
    result = run_inverse_design(config)
    elapsed = time.perf_counter() - start
    assert result.feasible is True
    assert elapsed < 5.0, f"Diseño inverso del Caso 1 tardó {elapsed:.2f} s (máximo 5 s)."


def test_progressive_failure_performance_v3() -> None:
    case = get_validation_case("V3")
    start = time.perf_counter()
    result = run_progressive_failure(
        case.laminate, case.load_case.N, case.load_case.M, d=1e-3
    )
    elapsed = time.perf_counter() - start
    assert result.r_lpf > result.r_fpf
    assert elapsed < 2.0, f"El fallo progresivo de V3 tardó {elapsed:.2f} s (máximo 2 s)."


def test_streamlit_app_boot_performance() -> None:
    start = time.perf_counter()
    at = AppTest.from_file(str(MAIN_PY), default_timeout=60)
    at.run()
    elapsed = time.perf_counter() - start
    assert not at.exception
    assert elapsed < 20.0, f"El arranque de la app tardó {elapsed:.2f} s (máximo 20 s)."
