"""Contraste contra las salidas crudas de eLamX² (oráculo independiente).

Se leen las tablas ``Global strains`` y ``Local layer results`` de los archivos
``*_salida_elamx.txt`` y se comparan con el motor CLT del proyecto. No se usa el
JSON intermedio: este es el contraste externo directo con eLamX².
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from core.clt import solve_clt
from core.failure import evaluate_laminate_failure
from core.presets import get_caso2_laminate, get_design_case, get_validation_case

pytestmark = [pytest.mark.spec, pytest.mark.oracle]

VALIDACION_DIR = (
    Path(__file__).resolve().parents[3] / "Herramienta_Tarea3" / "validacion_elamx"
)
CASES = ("V1", "V2", "V3", "Caso2")


def _result_text(code: str) -> str:
    path = VALIDACION_DIR / f"{code}_salida_elamx.txt"
    assert path.exists(), f"Falta la salida de eLamX²: {path}"
    return path.read_text(encoding="utf-8", errors="replace")


def _case_data(code: str):
    if code == "Caso2":
        laminate = get_caso2_laminate()
        load_case = get_design_case(2)
        return laminate, load_case.N_array, load_case.M_array
    case = get_validation_case(code)
    return case.laminate, case.load_case.N_array, case.load_case.M_array


def _grab(text: str, name: str) -> float:
    match = re.search(
        rf"\b{name}\s*=\s*([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)",
        text,
    )
    assert match, f"No se encontró '{name}' en la salida de eLamX²."
    return float(match.group(1))


def _global_vectors(text: str) -> tuple[np.ndarray, np.ndarray]:
    strains = np.array([_grab(text, "exx"), _grab(text, "eyy"), _grab(text, "gxy")])
    curvatures = np.array([_grab(text, "kxx"), _grab(text, "kyy"), _grab(text, "kxy")])
    return strains, curvatures


def _local_table(text: str) -> dict[tuple[int, str], list[float]]:
    marker = "Local layer results"
    assert marker in text, "La salida de eLamX² no contiene 'Local layer results'."
    section = text.split(marker, 1)[1]
    parsed: dict[tuple[int, str], list[float]] = {}
    current_ply: int | None = None
    for line in section.splitlines():
        parts = line.split()
        if not parts:
            continue
        if "upper" in parts:
            index = parts.index("upper")
            current_ply = int(parts[0])
            face = "upper"
            values = parts[index + 1 : index + 8]
        elif "lower" in parts:
            index = parts.index("lower")
            face = "lower"
            values = parts[index + 1 : index + 8]
        else:
            continue
        assert current_ply is not None and len(values) == 7, f"Línea inesperada: {line!r}"
        parsed[(current_ply, face)] = [float(value) for value in values]
    assert parsed, "No se pudo extraer la tabla local de eLamX²."
    return parsed


def _assert_close(calculated: float, reference: float, label: str, abs_floor: float) -> None:
    calc = float(calculated)
    ref = float(reference)
    if abs(ref) <= abs_floor:
        assert abs(calc) <= abs_floor * 10.0, f"{label}: calculado={calc!r}, referencia≈0"
        return
    relative_pct = abs(calc - ref) / abs(ref) * 100.0
    assert relative_pct <= 0.01, (
        f"{label}: calculado={calc!r}, eLamX²={ref!r}, error={relative_pct:.6g} % > 0,01 %"
    )


@pytest.mark.parametrize("code", CASES)
def test_raw_elamx_global_strains_and_curvatures(code: str) -> None:
    laminate, N, M = _case_data(code)
    strains_ref, curvatures_ref = _global_vectors(_result_text(code))
    clt = solve_clt(laminate, N, M)

    for index, label in enumerate(("exx", "eyy", "gxy")):
        _assert_close(clt.eps0[index], strains_ref[index], f"{code} {label}", 1e-12)
    for index, label in enumerate(("kxx", "kyy", "kxy")):
        _assert_close(clt.kappa[index], curvatures_ref[index], f"{code} {label}", 1e-15)


@pytest.mark.parametrize("code", CASES)
def test_raw_elamx_local_layer_table(code: str) -> None:
    laminate, N, M = _case_data(code)
    clt = solve_clt(laminate, N, M)
    parsed = _local_table(_result_text(code))
    assert len(parsed) == 2 * len(clt.layers), f"{code}: número de caras distinto"

    for (ply_index, face), values in parsed.items():
        layer = clt.layers[ply_index - 1]
        sigma = layer.sigma_12_sup if face == "upper" else layer.sigma_12_inf
        strain = layer.eps_12_sup if face == "upper" else layer.eps_12_inf
        for component, reference, label in zip(
            sigma, values[:3], ("s11", "s22", "s12")
        ):
            _assert_close(component, reference, f"{code} L{ply_index} {face} {label}", 1e-9)
        for component, reference, label in zip(
            strain, values[3:6], ("e11", "e22", "e12")
        ):
            _assert_close(component, reference, f"{code} L{ply_index} {face} {label}", 1e-12)


@pytest.mark.parametrize("code", ("V3", "Caso2"))
def test_raw_elamx_first_ply_failure_rf(code: str) -> None:
    laminate, N, M = _case_data(code)
    clt = solve_clt(laminate, N, M)
    failure = evaluate_laminate_failure(clt, laminate)
    parsed = _local_table(_result_text(code))
    min_rf = min(values[6] for values in parsed.values())
    _assert_close(failure.r_fpf, min_rf, f"{code} R_FPF", 1e-12)
