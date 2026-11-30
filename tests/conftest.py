"""Configuración y fixtures compartidas de pytest para eLamX² Lite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.models import Laminate, Material
from core.presets import (
    get_caso2_laminate,
    get_material_preset,
    get_validation_case,
)


def pytest_configure(config: pytest.Config) -> None:
    """Registra los marcadores de la suite de cumplimiento de la Tarea 3."""
    markers = {
        "spec": "Contraste directo contra la consigna oficial (.docx)",
        "oracle": "Contraste contra las salidas crudas de eLamX²",
        "reference": "Integridad de los archivos de referencia",
        "performance": "Presupuestos de tiempo de la herramienta",
        "usability": "Verificación de usabilidad de la rúbrica",
        "acceptance": "Criterios de aceptación de la Tarea 3",
    }
    for name, description in markers.items():
        config.addinivalue_line("markers", f"{name}: {description}")


@pytest.fixture
def material_a() -> Material:
    return get_material_preset("A")


@pytest.fixture
def material_b() -> Material:
    return get_material_preset("B")


@pytest.fixture
def material_v() -> Material:
    return get_material_preset("V")


@pytest.fixture
def v1_laminate() -> Laminate:
    return get_validation_case("V1").laminate


@pytest.fixture
def v2_laminate() -> Laminate:
    return get_validation_case("V2").laminate


@pytest.fixture
def v3_laminate() -> Laminate:
    return get_validation_case("V3").laminate


@pytest.fixture
def caso2_laminate() -> Laminate:
    return get_caso2_laminate()
