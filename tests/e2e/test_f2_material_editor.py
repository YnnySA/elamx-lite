"""Feature F2 E2E Tests: Material Properties, Safe Float Parsing & Physical Validation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import all_visible_text, find_widget, normalize_text


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f2
def test_t1_f2_01_safe_parse_float_valid_formats(core_models):
    cases = [
        ("140", 140.0),
        ("0.30", 0.30),
        ("0,28", 0.28),
        ("-0,5", -0.5),
        (" 1.5e3 ", 1500.0),
        (40, 40.0),
        (0.25, 0.25),
    ]
    for raw, expected in cases:
        parsed = core_models.safe_parse_float(raw)
        assert math.isclose(parsed, expected, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.tier1
@pytest.mark.f2
def test_t1_f2_02_material_nu21_reciprocity(make_material):
    for key in ("A", "B", "V"):
        mat = make_material(key)
        expected = mat.nu12 * (mat.E2 / mat.E1)
        assert math.isclose(mat.nu21, expected, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.tier1
@pytest.mark.f2
def test_t1_f2_03_material_has_strengths_flag(make_material):
    assert make_material("A").has_strengths is True
    assert make_material("B").has_strengths is True
    assert make_material("V").has_strengths is False


@pytest.mark.tier1
@pytest.mark.f2
def test_t1_f2_04_material_positive_compression_magnitudes(make_material):
    mat_a = make_material("A")
    mat_b = make_material("B")
    assert mat_a.Xc == 1200.0 and mat_a.Yc == 200.0
    assert mat_b.Xc == 700.0 and mat_b.Yc == 140.0


@pytest.mark.tier1
@pytest.mark.f2
def test_t1_f2_05_material_f12_star_configurable(core_models, make_material, make_laminate, core_clt, core_failure):
    mats = [make_material("A", f12_star=f12) for f12 in (-0.5, -0.25, 0.0)]
    assert [m.f12_star for m in mats] == [-0.5, -0.25, 0.0]

    rfs = []
    for m in mats:
        res = core_failure.evaluate_rf((500.0, 25.0, 0.0), m, core_models.FailureCriterion.TSAI_WU)
        rfs.append(res.rf)
    assert len({round(r, 6) for r in rfs}) == 3


# =============================================================================
# Tier 2 — Negative, Boundary & Physical/Numeric Edge Cases (11 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize("bad_input", ["", "   ", "abc", "--", None])
def test_t2_f2_01_safe_parse_float_rejects_empty_and_alpha(core_models, bad_input):
    with pytest.raises((ValueError, TypeError)):
        core_models.safe_parse_float(bad_input)


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize("bad_input", ["nan", "NaN", "inf", "-inf", float("nan"), float("inf")])
def test_t2_f2_02_safe_parse_float_rejects_nan_inf(core_models, bad_input):
    with pytest.raises(ValueError):
        core_models.safe_parse_float(bad_input)


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize("bad_input", ["1,234.56", "1.2.3", "1,2,3"])
def test_t2_f2_03_safe_parse_float_rejects_ambiguous_multi_separators(core_models, bad_input):
    with pytest.raises(ValueError):
        core_models.safe_parse_float(bad_input)


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize("bad_e1", [0.0, -140000.0])
def test_t2_f2_04_material_rejects_non_positive_e1(make_material, bad_e1):
    with pytest.raises(ValueError):
        make_material("A", E1=bad_e1)


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize(
    ("field", "val"),
    [("E2", 0.0), ("E2", -10.0), ("G12", 0.0), ("G12", -5.0)],
)
def test_t2_f2_05_material_rejects_non_positive_e2_g12(make_material, field, val):
    with pytest.raises(ValueError):
        make_material("A", **{field: val})


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize("bad_t", [0.0, -0.15])
def test_t2_f2_06_material_rejects_non_positive_thickness(make_material, bad_t):
    with pytest.raises(ValueError):
        make_material("A", default_thickness=bad_t)


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize(
    ("e1", "e2", "bad_nu12"),
    [
        (40_000.0, 10_000.0, 2.0),                     # exact dyadic delta == 0.0
        (140_000.0, 10_000.0, math.sqrt(14.0) + 1e-9), # strictly negative past float64 eps
    ],
)
def test_t2_f2_07_material_rejects_poisson_instability(make_material, e1, e2, bad_nu12):
    with pytest.raises(ValueError):
        make_material("A", E1=e1, E2=e2, nu12=bad_nu12)


@pytest.mark.tier2
@pytest.mark.f2
def test_t2_f2_08_material_negative_nu12_within_vs_outside_bound(make_material):
    valid = make_material("A", E1=140_000.0, E2=10_000.0, nu12=-0.2)
    assert valid.nu21 < 0.0
    with pytest.raises(ValueError):
        make_material("A", E1=140_000.0, E2=10_000.0, nu12=-4.0)


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize(
    ("field", "val"),
    [("Xt", 0.0), ("Xc", -1200.0), ("Xc", 0.0), ("Yt", 0.0), ("Yc", -200.0), ("S", 0.0)],
)
def test_t2_f2_09_material_rejects_non_positive_strengths(make_material, field, val):
    with pytest.raises(ValueError):
        make_material("A", **{field: val})


@pytest.mark.tier2
@pytest.mark.f2
@pytest.mark.parametrize("bad_f12", [-1.0, 1.0, -1.5, 1.5])
def test_t2_f2_10_material_rejects_invalid_f12_star(make_material, bad_f12):
    with pytest.raises(ValueError):
        make_material("A", f12_star=bad_f12)


@pytest.mark.tier2
@pytest.mark.f2
def test_t2_f2_11_material_extreme_orthotropy_stable(make_material, core_clt):
    mat = make_material("A", E1=1_000_000.0, E2=1_000.0, nu12=0.30, G12=5_000.0)
    Q = core_clt.compute_Q(mat)
    eigvals = np.linalg.eigvalsh(Q)
    assert np.all(eigvals > 0.0)


# =============================================================================
# Tier 3 — Streamlit AppTest UI Test (1 test)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f2
def test_t3_ui_03_apptest_material_editor_comma_parse_and_validation(app_runner):
    at = app_runner()

    # Locate material numeric/text inputs across main/sidebar
    all_inputs = list(at.text_input) + list(at.number_input)
    nu_widget = find_widget(all_inputs, "nu12", "ν12", "poisson", required=False)
    e1_widget = find_widget(all_inputs, "e1", "e₁", required=False)

    if nu_widget is None or e1_widget is None:
        # Check inside tabs if Material Editor is in a tab
        for tab in at.tabs:
            tab_inputs = list(tab.text_input) + list(tab.number_input)
            nu_widget = nu_widget or find_widget(tab_inputs, "nu12", "ν12", "poisson", required=False)
            e1_widget = e1_widget or find_widget(tab_inputs, "e1", "e₁", required=False)

    assert e1_widget is not None, "Material Editor E1 input widget not found"
    assert nu_widget is not None, "Material Editor nu12 input widget not found"

    # Test comma decimal if text_input, or valid float if number_input
    if hasattr(nu_widget, "input"):
        nu_widget.input("0,28").run()
    else:
        nu_widget.set_value(0.28).run()
    assert not at.exception

    # Invalid negative E1 must trigger UI validation error/warning without crashing
    if hasattr(e1_widget, "input"):
        e1_widget.input("-50").run()
    else:
        e1_widget.set_value(-50.0).run()
    assert not at.exception
    has_feedback = bool(at.error or at.warning) or (
        "error" in normalize_text(all_visible_text(at))
        or "mayor" in normalize_text(all_visible_text(at))
        or "positiv" in normalize_text(all_visible_text(at))
    )
    assert has_feedback, "Invalid E1 <= 0 should display Spanish error/warning feedback"
