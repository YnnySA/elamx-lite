"""Feature F1 E2E Tests: Sidebar Explorer, Presets (Tabla 2/3/4), and UI Scope."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    all_visible_text,
    all_widget_labels,
    extract_case_field,
    fetch_design_case,
    fetch_preset_material,
    fetch_validation_case,
    normalize_text,
    preload_case,
)


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (7 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_01_preset_material_a_tabla3(core_presets, ref_materials):
    mat = fetch_preset_material(core_presets, "A")
    ref = ref_materials["A"]
    assert math_close(mat.E1, ref["E1"])
    assert math_close(mat.E2, ref["E2"])
    assert math_close(mat.G12, ref["G12"])
    assert math_close(mat.nu12, ref["nu12"])
    assert math_close(mat.Xt, ref["Xt"])
    assert math_close(mat.Xc, ref["Xc"])
    assert math_close(mat.Yt, ref["Yt"])
    assert math_close(mat.Yc, ref["Yc"])
    assert math_close(mat.S, ref["S"])
    assert math_close(mat.default_thickness, ref["default_thickness"])
    assert math_close(mat.f12_star, ref["f12_star"])
    assert mat.has_strengths is True


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_02_preset_material_b_tabla3(core_presets, ref_materials):
    mat = fetch_preset_material(core_presets, "B")
    ref = ref_materials["B"]
    assert math_close(mat.E1, ref["E1"])
    assert math_close(mat.E2, ref["E2"])
    assert math_close(mat.G12, ref["G12"])
    assert math_close(mat.nu12, ref["nu12"])
    assert math_close(mat.Xt, ref["Xt"])
    assert math_close(mat.Xc, ref["Xc"])
    assert math_close(mat.Yt, ref["Yt"])
    assert math_close(mat.Yc, ref["Yc"])
    assert math_close(mat.S, ref["S"])
    assert math_close(mat.default_thickness, ref["default_thickness"])
    assert math_close(mat.f12_star, ref["f12_star"])
    assert mat.has_strengths is True


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_03_preset_material_v_tabla3(core_presets, ref_materials):
    mat = fetch_preset_material(core_presets, "V")
    ref = ref_materials["V"]
    assert math_close(mat.E1, ref["E1"])
    assert math_close(mat.E2, ref["E2"])
    assert math_close(mat.G12, ref["G12"])
    assert math_close(mat.nu12, ref["nu12"])
    assert math_close(mat.default_thickness, ref["default_thickness"])
    assert mat.has_strengths is False


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_04_preset_validation_v1_v2_v3(core_presets, ref_validation_cases):
    for key, ref in ref_validation_cases.items():
        case = fetch_validation_case(core_presets, key)
        N = np.asarray(extract_case_field(case, "N", "loads_N", required=True), dtype=float)
        M = np.asarray(extract_case_field(case, "M", "loads_M", required=True), dtype=float)
        assert N.shape == (3,) and np.all(np.isfinite(N))
        assert M.shape == (3,) and np.all(np.isfinite(M))
        assert np.allclose(N, ref["N"], atol=1e-9), f"{key} N mismatch: {N}"
        assert np.allclose(M, ref["M"], atol=1e-9), f"{key} M mismatch: {M}"
        lam = extract_case_field(case, "laminate")
        if lam is not None:
            assert len(lam.expanded_plies()) == ref["n"]
            assert math_close(sum(p.thickness for p in lam.expanded_plies()), ref["h"])


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_05_preset_design_cases_1_to_6(core_presets, ref_design_cases):
    for idx in range(1, 7):
        case = fetch_design_case(core_presets, idx)
        ref = ref_design_cases[idx]
        N = np.asarray(extract_case_field(case, "N", "loads_N", required=True), dtype=float)
        M = np.asarray(extract_case_field(case, "M", "loads_M", required=True), dtype=float)
        assert N.shape == (3,) and np.all(np.isfinite(N))
        assert M.shape == (3,) and np.all(np.isfinite(M))
        assert np.allclose(N, ref["N"], atol=1e-9), f"Caso {idx} N mismatch"
        assert np.allclose(M, ref["M"], atol=1e-9), f"Caso {idx} M mismatch"
        reqs = extract_case_field(case, "requirements", "design_requirements", required=True)
        assert math_close(reqs.r_min, 1.0)
        if ref["max_eps0"] is not None:
            assert math_close(reqs.max_eps0, ref["max_eps0"])
        if ref["min_exf_gpa"] is not None:
            assert math_close(reqs.min_exf_gpa, ref["min_exf_gpa"])


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_06_preset_design_cases_7_to_11(core_presets, ref_design_cases):
    for idx in range(7, 12):
        case = fetch_design_case(core_presets, idx)
        ref = ref_design_cases[idx]
        N = np.asarray(extract_case_field(case, "N", "loads_N", required=True), dtype=float)
        M = np.asarray(extract_case_field(case, "M", "loads_M", required=True), dtype=float)
        assert N.shape == (3,) and np.all(np.isfinite(N))
        assert M.shape == (3,) and np.all(np.isfinite(M))
        assert np.allclose(N, ref["N"], atol=1e-9), f"Caso {idx} N mismatch"
        assert np.allclose(M, ref["M"], atol=1e-9), f"Caso {idx} M mismatch"
        reqs = extract_case_field(case, "requirements", "design_requirements", required=True)
        assert math_close(reqs.r_min, 1.0)
        if ref["max_kappa_m"] is not None:
            assert math_close(reqs.max_kappa_m, ref["max_kappa_m"])
        if ref["max_eps0"] is not None:
            assert math_close(reqs.max_eps0, ref["max_eps0"])


@pytest.mark.tier1
@pytest.mark.f1
def test_t1_f1_07_preset_canonical_units_consistency(core_presets):
    for key in ("A", "B", "V"):
        mat = fetch_preset_material(core_presets, key)
        assert mat.E1 >= 1000.0, f"{key} E1 must be in MPa (>=1000)"
        assert mat.E2 >= 1000.0, f"{key} E2 must be in MPa (>=1000)"
        assert mat.G12 >= 1000.0, f"{key} G12 must be in MPa (>=1000)"
        assert 0.05 <= mat.default_thickness < 1.0, f"{key} thickness must be in mm"


# =============================================================================
# Tier 2 — Negative, Boundary & Isolation Edge Cases (3 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f1
def test_t2_f1_01_preset_isolation_no_shared_mutation(core_presets, ref_materials):
    mat1 = fetch_preset_material(core_presets, "A")
    try:
        mat1.E1 = 999.0
    except (AttributeError, TypeError):
        # Frozen/immutable preset also guarantees isolation
        pass
    mat2 = fetch_preset_material(core_presets, "A")
    assert math_close(mat2.E1, ref_materials["A"]["E1"])


@pytest.mark.tier2
@pytest.mark.f1
def test_t2_f1_02_unknown_preset_lookup_raises(core_presets):
    getter_mat = (
        getattr(core_presets, "get_material", None)
        or getattr(core_presets, "get_preset_material", None)
        or getattr(core_presets, "get_material_preset", None)
    )
    if callable(getter_mat):
        with pytest.raises((KeyError, ValueError)):
            getter_mat("Material_Z_Inexistente")
    else:
        for attr in ("PRESET_MATERIALS", "MATERIALS", "MATERIALES"):
            mapping = getattr(core_presets, attr, None)
            if isinstance(mapping, Mapping):
                assert "Material_Z_Inexistente" not in mapping
                break
        else:
            pytest.fail("No preset material lookup exposed on core.presets")

    getter_case = getattr(core_presets, "get_design_case", None)
    if callable(getter_case):
        with pytest.raises((KeyError, ValueError, IndexError)):
            getter_case(99)


@pytest.mark.tier2
@pytest.mark.f1
def test_t2_f1_03_out_of_scope_elamx_features_absent(
    core_models, core_presets, core_clt, core_failure, core_inverse
):
    prohibited_tokens = (
        "buckling",
        "pandeo",
        "vibration",
        "modal",
        "hygrothermal",
        "higrotermic",
        "puck",
        "larc03",
        "hashin",
        "envelope_3d",
    )
    for mod in (core_models, core_presets, core_clt, core_failure, core_inverse):
        exported = " ".join(dir(mod)).lower()
        for tok in prohibited_tokens:
            assert tok not in exported, f"Out-of-scope symbol '{tok}' exposed in {mod.__name__}"


# =============================================================================
# Tier 3 — Streamlit AppTest UI Tests (2 tests)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f1
def test_t3_ui_01_apptest_boot_spanish_layout_and_scope_exclusion(app_runner):
    at = app_runner()
    visible_norm = normalize_text(all_visible_text(at))
    sidebar_norm = normalize_text(
        "\n".join(str(getattr(e, "value", "")) for e in getattr(at.sidebar, "markdown", []))
        + " "
        + " ".join(all_widget_labels(at))
    )

    # Sidebar explorer & Spanish core terminology present
    assert "material" in sidebar_norm
    assert "laminad" in sidebar_norm

    # Prohibited out-of-scope eLamX2 modules must not appear as tools/tabs
    prohibited_ui = (
        "pandeo",
        "buckling",
        "vibracion",
        "frecuencias naturales",
        "higrotermic",
        "hygrothermal",
        "envolvente 3d",
        "failure envelope 3d",
        "snap-through",
    )
    for term in prohibited_ui:
        assert term not in visible_norm, f"Out-of-scope eLamX2 tool '{term}' found in UI"

    # Untranslated primary English eLamX2 headings must not appear
    for english_leak in ("material editor", "reserve factor", "effective stiffness", "new laminate"):
        assert english_leak not in visible_norm, f"Untranslated English label '{english_leak}'"


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f1
def test_t3_ui_02_apptest_explorer_preload_materials_and_cases(app_runner):
    at = app_runner()
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))
    text = normalize_text(all_main_text(at))
    assert "250" in text, f"Expected Caso 2 load (250) in main workspace after preload, got: {text[:400]}"


def math_close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
