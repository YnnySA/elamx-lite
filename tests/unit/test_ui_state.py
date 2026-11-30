"""Pruebas de la capa de estado de la interfaz: unidades, parseo y validación física."""

from __future__ import annotations

import math

import numpy as np
import pytest

from components.formatting import ascii_layup, fmt_num
from core.clt import assemble_ABD
from core.models import FailureCriterion
from state import build_laminate, build_load_vectors, build_material, build_requirements

BASE_MATERIAL = {
    "mat_E1": "140",
    "mat_E2": "10",
    "mat_nu12": "0.30",
    "mat_G12": "5",
    "mat_Xt": "1500",
    "mat_Xc": "1200",
    "mat_Yt": "50",
    "mat_Yc": "200",
    "mat_S": "70",
    "mat_f12": "-0.5",
    "mat_t": "0.15",
}


def _material(**overrides):
    values = dict(BASE_MATERIAL)
    values.update(overrides)
    return build_material("Material A", values)


def test_material_gpa_to_mpa() -> None:
    material = _material()
    assert material.E1 == pytest.approx(140_000.0)
    assert material.E2 == pytest.approx(10_000.0)
    assert material.G12 == pytest.approx(5_000.0)
    assert material.nu12 == pytest.approx(0.30)
    assert material.default_thickness == pytest.approx(0.15)


def test_material_accepts_comma_decimal() -> None:
    material = _material(mat_nu12="0,28", mat_E1="40,5")
    assert material.nu12 == pytest.approx(0.28)
    assert material.E1 == pytest.approx(40_500.0)


def test_material_rejects_non_positive_e1() -> None:
    with pytest.raises(ValueError, match="mayor"):
        _material(mat_E1="-50")


def test_material_rejects_poisson_instability() -> None:
    with pytest.raises(ValueError, match="Poisson"):
        _material(mat_E1="10", mat_E2="10", mat_nu12="1.2")


def test_material_all_strengths_or_none() -> None:
    without = _material(mat_Xt="", mat_Xc="", mat_Yt="", mat_Yc="", mat_S="")
    assert without.has_strengths is False
    with pytest.raises(ValueError, match="cinco resistencias"):
        _material(mat_Xc="")


def test_material_rejects_invalid_numeric_format() -> None:
    with pytest.raises(ValueError):
        _material(mat_E1="1,500.5")


def test_build_laminate_symmetric_suffix() -> None:
    laminate = build_laminate(
        "[0/±45/90]s", False, "0.15", _material(), FailureCriterion.TSAI_WU
    )
    assert laminate.symmetric is True
    assert laminate.num_plies == 8
    angles = [ply.angle for ply in laminate.expanded_plies()]
    assert angles == [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def test_build_laminate_subscript_multiplicity() -> None:
    laminate = build_laminate("[90_2]s", True, "0.15", _material(), FailureCriterion.TSAI_WU)
    assert laminate.num_plies == 4
    assert [ply.angle for ply in laminate.expanded_plies()] == [90.0, 90.0, 90.0, 90.0]


def test_build_laminate_asymmetric_has_nonzero_b() -> None:
    laminate = build_laminate("0/90", False, "0.15", _material(), FailureCriterion.TSAI_WU)
    assert laminate.num_plies == 2
    abd = assemble_ABD(laminate)
    assert abd.is_asymmetric is True
    assert np.max(np.abs(abd.B)) > 0.0


def test_build_laminate_rejects_non_positive_thickness() -> None:
    with pytest.raises(ValueError, match="espesor"):
        build_laminate("[0/90]s", True, "0", _material(), FailureCriterion.TSAI_WU)


def test_build_load_vectors_comma_and_missing() -> None:
    values = {
        "N_x": "200,0",
        "N_y": "0",
        "N_xy": "100",
        "M_x": "50",
        "M_y": "0",
        "M_xy": "0",
    }
    N, M = build_load_vectors(values)
    assert N == pytest.approx([200.0, 0.0, 100.0])
    assert M == pytest.approx([50.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="obligatorio"):
        build_load_vectors({"N_x": "1"})


def test_build_requirements_percent_and_optional() -> None:
    requirements = build_requirements(
        {
            "req_rmin": "1.0",
            "req_eps0": "0.5",
            "req_kappa": "",
            "req_ex": "",
            "req_exf": "60",
        }
    )
    assert requirements.max_eps0 == pytest.approx(0.005)
    assert requirements.max_kappa_m is None
    assert requirements.min_ex_gpa is None
    assert requirements.min_exf_gpa == pytest.approx(60.0)


def test_build_requirements_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        build_requirements({"req_rmin": "0", "req_eps0": "", "req_kappa": "", "req_ex": "", "req_exf": ""})


def test_fmt_num_infinito_y_none() -> None:
    assert fmt_num(math.inf) == "∞"
    assert fmt_num(-math.inf) == "-∞"
    assert fmt_num(None) == "—"
    assert fmt_num(0.0) == "0"


def test_ascii_layup_restores_editable_subscripts() -> None:
    assert ascii_layup("[(±45)₂/0/90]s") == "[(±45)2/0/90]s"
