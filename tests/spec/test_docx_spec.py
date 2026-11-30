"""Contraste directo de los presets contra las Tablas 2, 3 y 4 del documento oficial.

Este módulo usa el archivo ``Tarea3_Diseño de Laminados.docx`` como oráculo:
si una tabla de la consigna cambia, o si un preset se transcribe mal, la prueba falla.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest
from docx import Document

from core.inverse import SEQUENCE_ORDER
from core.models import safe_parse_float
from core.presets import get_design_case, get_material_preset, get_validation_case

pytestmark = pytest.mark.spec

TAREA03_DIR = Path(__file__).resolve().parents[3]
DOCX_CANDIDATES = [
    path
    for path in TAREA03_DIR.glob("*Dise*o de Laminados.docx")
    if not path.name.startswith("~$")
]


def _num(text: str) -> float:
    """Convierte números del documento (coma decimal y signo menos Unicode)."""
    return safe_parse_float(text.strip().replace("−", "-").replace("–", "-"))


def _vec(text: str) -> tuple[float, float, float]:
    parts = [part for part in text.split(",") if part.strip()]
    if len(parts) != 3:
        raise AssertionError(f"Se esperaban 3 componentes en '{text}', se obtuvieron {len(parts)}.")
    return tuple(_num(part) for part in parts)  # type: ignore[return-value]


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).strip().lower()


@pytest.fixture(scope="module")
def doc_tables() -> list[list[list[str]]]:
    assert DOCX_CANDIDATES, f"No se encontró la consigna oficial en {TAREA03_DIR}"
    document = Document(str(DOCX_CANDIDATES[0]))
    return [
        [[cell.text.strip() for cell in row.cells] for row in table.rows]
        for table in document.tables
    ]


def test_docx_tabla1_secuencias_s1_s2_s3(doc_tables) -> None:
    """Tabla 1: las tres secuencias del método inverso, en orden S1, S2, S3."""
    rows = doc_tables[0]
    assert rows[0][0].strip() == "Secuencia"
    assert [row[0].strip() for row in rows[1:]] == list(SEQUENCE_ORDER)
    expected = {
        "S1": "[±45/0/90]",
        "S2": "[0/±45/90]",
        "S3": "[90/±45/0]",
    }
    for row in rows[1:]:
        assert row[1].replace(" ", "") == expected[row[0].strip()]


def test_docx_tabla2_casos_v1_v2_v3(doc_tables) -> None:
    """Tabla 2: laminado, carga y valores de referencia de V1, V2 y V3."""
    rows = doc_tables[1]
    assert rows[0][0].strip() == "Caso"
    expected_tokens = {
        "V1": ("1,48", "-4,2"),
        "V2": ("2,95", "-1,66", "-0,71"),
        "V3": ("1,60", "2,29", "3,02"),
    }
    for row in rows[1:]:
        code = row[0].strip()
        case = get_validation_case(code)

        assert row[2].strip() == case.laminate.compact_notation()

        load = row[3]
        if load.startswith("Nx"):
            value = _num(load.split("=")[1].split("kN/m")[0])
            assert case.load_case.N == pytest.approx((value, 0.0, 0.0), abs=1e-12)
            assert case.load_case.M == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
        elif load.startswith("Mx"):
            value = _num(load.split("=")[1].split("N·m/m")[0])
            assert case.load_case.M == pytest.approx((value, 0.0, 0.0), abs=1e-12)
            assert case.load_case.N == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
        else:
            pytest.fail(f"Carga no reconocida en Tabla 2 para {code}: {load!r}")

        expected_text = row[4].replace("−", "-").replace("–", "-")
        for token in expected_tokens[code]:
            assert token in expected_text, f"{code}: falta '{token}' en {row[4]!r}"

        refs = case.reference_values
        if code == "V1":
            assert abs(refs["eps0_x"] * 1000.0 - 1.48) <= 0.01 * 1.48
            assert abs(refs["eps0_y"] * 1e5 + 4.2) <= 0.01 * 4.2
        elif code == "V2":
            for key, target in (
                ("kappa_x_m", 2.95),
                ("kappa_y_m", -1.66),
                ("kappa_xy_m", -0.71),
            ):
                assert abs(refs[key] - target) <= 0.01 * abs(target)
        elif code == "V3":
            assert abs(refs["r_fpf"] - 1.60) <= 0.01 * 1.60
            assert abs(refs["r_lpf"] - 3.02) <= 0.01 * 3.02


def test_docx_tabla3_materiales_a_y_b(doc_tables) -> None:
    """Tabla 3: propiedades de los Materiales A y B (módulos en GPa en el documento)."""
    rows = doc_tables[2]
    assert rows[0][0].strip() == "Material"
    for row in rows[1:]:
        key = row[0].split()[0]
        material = get_material_preset(key)

        assert material.E1 == pytest.approx(_num(row[1]) * 1000.0)
        assert material.E2 == pytest.approx(_num(row[2]) * 1000.0)
        assert material.G12 == pytest.approx(_num(row[3]) * 1000.0)
        assert material.nu12 == pytest.approx(_num(row[4]))
        assert material.Xt == pytest.approx(_num(row[5]))
        assert material.Xc == pytest.approx(_num(row[6]))
        assert material.Yt == pytest.approx(_num(row[7]))
        assert material.Yc == pytest.approx(_num(row[8]))
        assert material.S == pytest.approx(_num(row[9]))
        assert material.default_thickness == pytest.approx(_num(row[10]))
        assert material.f12_star == pytest.approx(-0.5)


def test_docx_tabla4_los_11_casos_de_diseno(doc_tables) -> None:
    """Tabla 4: material, {N}, {M} y requisito adicional de los 11 casos."""
    rows = doc_tables[3]
    assert rows[0][0].strip() == "Grupo"
    assert len(rows) - 1 == 11

    for row in rows[1:]:
        case_id = int(row[0])
        case = get_design_case(case_id)

        assert _norm(row[1]) == _norm(case.load_type), f"Caso {case_id}: tipo de carga"
        assert case.material_name == f"Material {row[2].strip()}"
        assert case.N == pytest.approx(_vec(row[3])), f"Caso {case_id}: N"
        assert case.M == pytest.approx(_vec(row[4])), f"Caso {case_id}: M"

        requirement = row[5]
        if "ε⁰" in requirement:
            match = re.search(r"≤\s*([\d,]+)\s*%", requirement)
            assert match, f"Caso {case_id}: requisito de deformación no parseable: {requirement!r}"
            assert case.requirements.max_eps0 == pytest.approx(_num(match.group(1)) / 100.0)
        elif "κ" in requirement:
            match = re.search(r"≤\s*([\d,]+)\s*m", requirement)
            assert match, f"Caso {case_id}: requisito de curvatura no parseable: {requirement!r}"
            assert case.requirements.max_kappa_m == pytest.approx(_num(match.group(1)))
        elif "Exf" in requirement:
            match = re.search(r"≥\s*([\d,]+)\s*GPa", requirement)
            assert match, f"Caso {case_id}: requisito de rigidez no parseable: {requirement!r}"
            assert case.requirements.min_exf_gpa == pytest.approx(_num(match.group(1)))
        else:
            pytest.fail(f"Caso {case_id}: requisito no reconocido: {requirement!r}")

        assert case.requirements.r_min == pytest.approx(1.0)
