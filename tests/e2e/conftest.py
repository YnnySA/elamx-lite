"""Shared fixtures, markers, lazy importers, and opaque-box references for E2E tests."""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# --- Canonical Workspace & Reference Paths ---
E2E_DIR = Path(__file__).resolve().parent
TESTS_DIR = E2E_DIR.parent
PROJECT_ROOT = TESTS_DIR.parent  # ...\Tarea 03\elamx_lite
APP_DIR = PROJECT_ROOT / "app"
MAIN_PY = APP_DIR / "main.py"

TAREA03_DIR = PROJECT_ROOT.parent  # ...\Tarea 03
HERRAMIENTA_DIR = TAREA03_DIR / "Herramienta_Tarea3"
VALIDACION_ELAMX_DIR = HERRAMIENTA_DIR / "validacion_elamx"
COMPARACION_JSON = VALIDACION_ELAMX_DIR / "comparacion_elamx.json"
CASO_2_ELAMX = TAREA03_DIR / "Caso_2.elamx"
V1_ELAMX = VALIDACION_ELAMX_DIR / "V1.elamx"
V2_ELAMX = VALIDACION_ELAMX_DIR / "V2.elamx"
V3_ELAMX = VALIDACION_ELAMX_DIR / "V3.elamx"
CASO2_ELAMX = VALIDACION_ELAMX_DIR / "Caso2.elamx"

# Ensure `core.*` and `components.*` resolve as top-level imports per PROJECT.md / AGENTS.md,
# and `PROJECT_ROOT` is available for package-qualified resolution if needed.
for _path_entry in (str(APP_DIR), str(PROJECT_ROOT)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)


def pytest_configure(config: pytest.Config) -> None:
    markers = [
        "tier1: Contract & core functional surface tests",
        "tier2: Negative, boundary, and physical/numeric edge-case tests",
        "tier3: Cross-feature integration and Streamlit AppTest UI tests",
        "tier4: End-to-end reference workflows and workspace integrity",
        "ui: Tests requiring Streamlit AppTest against app/main.py",
        "f1: Feature F1 - Explorer & Presets",
        "f2: Feature F2 - Material Editor & Validation",
        "f3: Feature F3 - Laminate Editor & Layup Parser",
        "f4: Feature F4 - CLT Engine & Force Calculation",
        "f5: Feature F5 - Failure Criteria & RF Ties",
        "f6: Feature F6 - Effective Engineering Constants",
        "f7: Feature F7 - Progressive Failure",
        "f8: Feature F8 - Inverse Laminate Design & 10 Fields",
        "f9: Feature F9 - Validation Tabla 2 & Section 5 Analysis",
        "f10: Feature F10 - .elamx XML Import & Export",
    ]
    for marker in markers:
        config.addinivalue_line("markers", marker)


# --- Lazy Module Importer (Collection-Safe, Runtime Hard-Fail) ---
def require_module(module_name: str) -> Any:
    """Import a module lazily inside tests/fixtures. Fails (never skips) if missing."""
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        pytest.fail(
            f"Required application module '{module_name}' could not be imported "
            f"(APP_DIR={APP_DIR}, exists={APP_DIR.exists()}): {type(exc).__name__}: {exc}"
        )


@pytest.fixture
def core_models():
    return require_module("core.models")


@pytest.fixture
def core_presets():
    return require_module("core.presets")


@pytest.fixture
def core_clt():
    return require_module("core.clt")


@pytest.fixture
def core_failure():
    return require_module("core.failure")


@pytest.fixture
def core_inverse():
    return require_module("core.inverse")


@pytest.fixture
def core_elamx_io():
    return require_module("core.elamx_io")


# --- Independent Reference Specifications (Opaque-Box Truth) ---
# Canonical internal units: moduli & strengths in MPa, thickness in mm,
# N in N/mm (=kN/m), M in N*mm/mm (=N*m/m), kappa in 1/mm (kappa_m = 1000 * kappa).
REF_MATERIALS: dict[str, dict[str, Any]] = {
    "A": {
        "name": "Material A (CFRP UD)",
        "E1": 140_000.0,
        "E2": 10_000.0,
        "G12": 5_000.0,
        "nu12": 0.30,
        "Xt": 1500.0,
        "Xc": 1200.0,
        "Yt": 50.0,
        "Yc": 200.0,
        "S": 70.0,
        "default_thickness": 0.15,
        "f12_star": -0.5,
        "has_strengths": True,
    },
    "B": {
        "name": "Material B (GFRP UD)",
        "E1": 40_000.0,
        "E2": 10_000.0,
        "G12": 4_000.0,
        "nu12": 0.28,
        "Xt": 1000.0,
        "Xc": 700.0,
        "Yt": 40.0,
        "Yc": 140.0,
        "S": 60.0,
        "default_thickness": 0.25,
        "f12_star": -0.5,
        "has_strengths": True,
    },
    "V": {
        "name": "Material V (Validación V1 y V2)",
        "E1": 160_000.0,
        "E2": 8_000.0,
        "G12": 4_500.0,
        "nu12": 0.30,
        "Xt": None,
        "Xc": None,
        "Yt": None,
        "Yc": None,
        "S": None,
        "default_thickness": 0.20,
        "f12_star": -0.5,
        "has_strengths": False,
    },
}

REF_VALIDATION_CASES: dict[str, dict[str, Any]] = {
    "V1": {
        "layup": "[0/90]s",
        "material": "V",
        "n": 4,
        "h": 0.80,
        "N": [100.0, 0.0, 0.0],
        "M": [0.0, 0.0, 0.0],
        "eps0": [1.4826091026688452e-3, -4.236026007625272e-5, 0.0],
        "kappa_m": [0.0, 0.0, 0.0],
        "A11": 67503.8,
        "A12": 1928.7,
        "A22": 67503.8,
        "A66": 3600.0,
        "D11": 6043.2,
        "D12": 102.862883,  # exact Q12*h^3/12 (eLamX prints 102.9 rounded to 1 decimal)
        "D22": 1157.2,
        "D66": 192.0,
        "Ex_mpa": 84310.8,
        "Ey_mpa": 84310.8,
        "Gxy_mpa": 4500.0,
        "nuxy": 0.02857,
        "Exf_mpa": 141423.1,
        "Eyf_mpa": 27081.0,
        "Gxyf_mpa": 4500.0,
        "nuxyf": 0.08889,
        "Ex_no_poisson_mpa": 84379.7,
        "Exf_no_poisson_mpa": 141637.4,
        "Eyf_no_poisson_mpa": 27122.0,
    },
    "V2": {
        "layup": "[0/+45/-45]s",
        "material": "V",
        "n": 6,
        "h": 1.20,
        "N": [0.0, 0.0, 0.0],
        "M": [50.0, 0.0, 0.0],
        "eps0": [0.0, 0.0, 0.0],
        "kappa_m": [2.947582685512125, -1.6582805652402481, -0.7143377637207565],
        "A11": 102605.5,
        "A12": 32080.6,
        "A22": 41530.7,
        "A66": 34587.5,
        "D11": 18330.2,
        "D12": 1903.8,
        "D22": 2857.9,
        "D16": 1221.5,
        "D26": 1221.5,
        "D66": 2204.7,
        "Ex_mpa": 64854.0,
        "Ey_mpa": 26250.3,
        "Gxy_mpa": 28823.0,
        "nuxy": 0.77245,
        "Exf_mpa": 117799.0,
        "Eyf_mpa": 14554.2,
        "Gxyf_mpa": 11616.9,
        "nuxyf": 0.56259,
        "Ex_no_poisson_mpa": 85504.6,
        "Ey_no_poisson_mpa": 34608.9,
        "Exf_no_poisson_mpa": 127292.7,
        "Eyf_no_poisson_mpa": 19846.3,
        "Gxyf_no_poisson_mpa": 15310.2,
    },
    "V3": {
        "layup": "[0/±45/90]s",
        "material": "A",
        "n": 8,
        "h": 1.20,
        "N": [200.0, 0.0, 0.0],
        "M": [0.0, 0.0, 0.0],
        "eps0": [3.082546497516858e-3, -9.595306245009848e-4, 0.0],
        "kappa_m": [0.0, 0.0, 0.0],
        "A11": 71842.6,
        "A12": 22363.0,
        "A22": 71842.6,
        "A66": 24739.8,
        "D11": 14341.8,
        "D12": 2261.9,
        "D22": 3743.7,
        "D16": 883.2,
        "D26": 883.2,
        "D66": 2547.1,
        "r_fpf": 1.5984082315803603,
        "r_step2": 2.2848,
        "r_lpf": 3.0184,
        "critical_plies": [4, 5],
        "Ex_mpa": 54067.9,
        "Ey_mpa": 54067.9,
        "Gxy_mpa": 20616.5,
        "nuxy": 0.31128,
        "Exf_mpa": 89742.5,
        "Eyf_mpa": 21978.9,
        "Gxyf_mpa": 16176.1,
        "nuxyf": 0.56894,
    },
}

REF_CASO2_BENCHMARK: dict[str, Any] = {
    "layup": "[(±45)_2/0/90]s",
    "material": "B",
    "n": 12,
    "h": 3.00,
    "N": [250.0, 250.0, 0.0],
    "M": [0.0, 0.0, 0.0],
    "eps0": [2.9388489208633088e-3, 2.9388489208633088e-3, 0.0],
    "kappa_m": [0.0, 0.0, 0.0],
    "A11": 61855.6,
    "A12": 23211.8,
    "A22": 61855.6,
    "A66": 26643.8,
    "D11": 42466.6,
    "D12": 22290.1,
    "D22": 40554.2,
    "D16": 3825.0,
    "D26": 3825.0,
    "D66": 24864.1,
    "Ex_mpa": 17715.1,
    "Ey_mpa": 17715.1,
    "Gxy_mpa": 8881.3,
    "nuxy": 0.37526,
    "Exf_mpa": 13375.1,
    "Eyf_mpa": 12764.3,
    "Gxyf_mpa": 10846.7,
    "nuxyf": 0.54301,
    "nuyxf": 0.51821,
    "sigma_local": (128.297, 38.3693, 0.0),
    "r_fpf": 1.1504490141979657,
    "r_lpf": 6.0015,
    "ratio_lpf_fpf": 5.2167,
}

REF_DESIGN_CASES: dict[int, dict[str, Any]] = {
    1:  {"mat": "A", "N": [800.0, 0.0, 0.0],    "M": [0.0, 0.0, 0.0],   "max_eps0": 0.004, "max_kappa_m": None, "min_exf_gpa": None},
    2:  {"mat": "B", "N": [250.0, 250.0, 0.0],  "M": [0.0, 0.0, 0.0],   "max_eps0": 0.005, "max_kappa_m": None, "min_exf_gpa": None},
    3:  {"mat": "A", "N": [0.0, 0.0, 250.0],    "M": [0.0, 0.0, 0.0],   "max_eps0": 0.006, "max_kappa_m": None, "min_exf_gpa": None},
    4:  {"mat": "A", "N": [-500.0, 150.0, 0.0], "M": [0.0, 0.0, 0.0],   "max_eps0": 0.004, "max_kappa_m": None, "min_exf_gpa": None},
    5:  {"mat": "B", "N": [300.0, 0.0, 120.0],  "M": [0.0, 0.0, 0.0],   "max_eps0": 0.006, "max_kappa_m": None, "min_exf_gpa": None},
    6:  {"mat": "A", "N": [0.0, 0.0, 0.0],      "M": [150.0, 0.0, 0.0], "max_eps0": None,  "max_kappa_m": None, "min_exf_gpa": 60.0},
    7:  {"mat": "B", "N": [0.0, 0.0, 0.0],      "M": [80.0, 80.0, 0.0], "max_eps0": None,  "max_kappa_m": 1.5,  "min_exf_gpa": None},
    8:  {"mat": "A", "N": [0.0, 0.0, 0.0],      "M": [0.0, 0.0, 60.0],  "max_eps0": None,  "max_kappa_m": 2.0,  "min_exf_gpa": None},
    9:  {"mat": "A", "N": [300.0, 0.0, 0.0],    "M": [80.0, 0.0, 0.0],  "max_eps0": None,  "max_kappa_m": 1.0,  "min_exf_gpa": None},
    10: {"mat": "B", "N": [0.0, 0.0, 100.0],    "M": [0.0, 0.0, 30.0],  "max_eps0": 0.008, "max_kappa_m": None, "min_exf_gpa": None},
    11: {"mat": "A", "N": [300.0, -150.0, 150.0], "M": [60.0, 20.0, 0.0], "max_eps0": 0.004, "max_kappa_m": None, "min_exf_gpa": None},
}

REF_TABLA4_N_MIN: dict[int, int] = {
    1: 16,
    2: 12,
    3: 12,
    4: 12,
    5: 14,
    6: 10,
    7: 12,
    8: 16,
    9: 14,
    10: 10,
    11: 14,
}


@pytest.fixture(scope="session")
def ref_materials() -> dict[str, dict[str, Any]]:
    return REF_MATERIALS


@pytest.fixture(scope="session")
def ref_validation_cases() -> dict[str, dict[str, Any]]:
    return REF_VALIDATION_CASES


@pytest.fixture(scope="session")
def ref_caso2_benchmark() -> dict[str, Any]:
    return REF_CASO2_BENCHMARK


@pytest.fixture(scope="session")
def ref_design_cases() -> dict[int, dict[str, Any]]:
    return REF_DESIGN_CASES


@pytest.fixture(scope="session")
def ref_tabla4_n_min() -> dict[int, int]:
    return REF_TABLA4_N_MIN


@pytest.fixture(scope="session")
def elamx_comparacion_data() -> dict[str, Any]:
    if not COMPARACION_JSON.exists():
        pytest.fail(f"Reference file missing: {COMPARACION_JSON}")
    return json.loads(COMPARACION_JSON.read_text(encoding="utf-8"))


@pytest.fixture
def make_material(core_models):
    def _factory(key: str, **overrides: Any):
        spec = dict(REF_MATERIALS[key])
        spec.update(overrides)
        return core_models.Material(
            name=spec["name"],
            E1=spec["E1"],
            E2=spec["E2"],
            nu12=spec["nu12"],
            G12=spec["G12"],
            Xt=spec["Xt"],
            Xc=spec["Xc"],
            Yt=spec["Yt"],
            Yc=spec["Yc"],
            S=spec["S"],
            f12_star=spec["f12_star"],
            default_thickness=spec["default_thickness"],
        )

    return _factory


@pytest.fixture
def make_laminate(core_models):
    def _factory(
        name: str,
        layup_str: str,
        mat: Any,
        thickness: float | None = None,
        criterion_name: str = "Tsai-Wu",
        symmetric: bool | None = None,
        with_middle_layer: bool = False,
        offset: float = 0.0,
        invert_z: bool = False,
    ):
        from tests.e2e._ui_helpers import parse_layup

        crit = core_models.FailureCriterion(criterion_name)
        t = thickness if thickness is not None else mat.default_thickness
        plies, parsed_sym = parse_layup(core_models, layup_str, mat, t, crit)
        sym = parsed_sym if symmetric is None else symmetric
        return core_models.Laminate(
            name=name,
            plies=plies,
            symmetric=sym,
            with_middle_layer=with_middle_layer,
            offset=offset,
            invert_z=invert_z,
        )

    return _factory


@pytest.fixture
def app_runner():
    """Run app/main.py via st.testing.v1.AppTest. Fails (never skips) if main.py is missing."""
    from streamlit.testing.v1 import AppTest

    if not MAIN_PY.exists():
        pytest.fail(f"Streamlit entrypoint not found at {MAIN_PY}")

    def _run(timeout: int = 30):
        at = AppTest.from_file(str(MAIN_PY), default_timeout=timeout)
        at.run()
        assert not at.exception, f"Uncaught Streamlit exception: {at.exception}"
        return at

    return _run


def rel_error_pct(calc: float, ref: float) -> float:
    """Compute percentage relative error |(calc - ref) / ref| * 100."""
    if ref == 0.0:
        return 0.0 if calc == 0.0 else math.inf
    return abs((calc - ref) / ref) * 100.0


def assert_rel_pct(calc: float, ref: float, max_pct: float = 0.01, label: str = "") -> None:
    """Assert relative percentage error <= max_pct (default 0.01%)."""
    err = rel_error_pct(calc, ref)
    assert err <= max_pct, (
        f"{label}: calc={calc!r} vs ref={ref!r} -> rel_err={err:.6g}% > {max_pct}%"
    )


def max_consecutive_plies(angles: list[float], tol: float = 1e-6) -> int:
    """Return max consecutive equal-angle plies across a full laminate sequence."""
    if not angles:
        return 0
    best = 1
    cur = 1
    for prev, nxt in zip(angles, angles[1:]):
        if abs((prev - nxt) % 360.0) < tol or abs(prev - nxt) < tol:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def zero_load_vectors() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(3, dtype=float), np.zeros(3, dtype=float)
