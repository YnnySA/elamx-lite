"""Feature F7 E2E Tests: Automatic Progressive Failure (d=1e-3, R_FPF -> R_LPF)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    collect_widgets,
    find_widget,
    normalize_text,
    preload_case,
)


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f7
def test_t1_f7_01_progressive_failure_v3_three_steps(
    make_material, make_laminate, core_failure, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V3"]
    mat_a = make_material("A")
    lam = make_laminate("V3", ref["layup"], mat_a)
    pf = core_failure.run_progressive_failure(
        lam, np.array(ref["N"]), np.array(ref["M"]), d=1e-3
    )

    assert pf.terminated_all_matrix_zero_fiber is False
    assert len(pf.steps) == 3
    assert_rel_pct(pf.r_fpf, ref["r_fpf"], 0.01, "V3 R_FPF")
    assert_rel_pct(pf.steps[1].load_factor, ref["r_step2"], 0.05, "V3 Step 2")
    assert_rel_pct(pf.r_lpf, ref["r_lpf"], 0.05, "V3 R_LPF")
    assert_rel_pct(pf.ratio_lpf_fpf, ref["r_lpf"] / ref["r_fpf"], 0.1, "V3 LPF/FPF")


@pytest.mark.tier1
@pytest.mark.f7
def test_t1_f7_02_progressive_failure_caso2_two_steps(
    make_material, make_laminate, core_failure, ref_caso2_benchmark
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_caso2_benchmark
    mat_b = make_material("B")
    lam = make_laminate("Caso2", ref["layup"], mat_b)
    pf = core_failure.run_progressive_failure(
        lam, np.array(ref["N"]), np.array(ref["M"]), d=1e-3
    )

    assert pf.terminated_all_matrix_zero_fiber is False
    assert len(pf.steps) == 2
    assert_rel_pct(pf.r_fpf, ref["r_fpf"], 0.05, "Caso2 R_FPF")
    assert_rel_pct(pf.r_lpf, ref["r_lpf"], 0.05, "Caso2 R_LPF")
    assert_rel_pct(pf.ratio_lpf_fpf, ref["ratio_lpf_fpf"], 0.1, "Caso2 ratio")
    assert "matriz" in normalize_text(str(pf.steps[0].mode))
    assert "fibra" in normalize_text(str(pf.steps[1].mode))


@pytest.mark.tier1
@pytest.mark.f7
def test_t1_f7_03_progressive_failure_degradation_rules_nu12_zero(
    core_models, make_material, make_laminate, core_clt, core_failure
):
    # [0/90]s under Nx=200: 90° plies fail first by matrix -> degraded to E2*1e-3, G12*1e-3, nu12=0
    # Verify final R_LPF matches exact post-matrix-degradation check on 0° ply (Tsai-Wu & MaxStress)
    mat_a = make_material("A")
    lam = make_laminate("Cross", "[0/90]s", mat_a)
    pf = core_failure.run_progressive_failure(
        lam, np.array([200.0, 0.0, 0.0]), np.zeros(3), d=1e-3
    )
    assert len(pf.steps) >= 2
    assert "matriz" in normalize_text(str(pf.steps[0].mode))
    assert "fibra" in normalize_text(str(pf.steps[-1].mode))

    # Independently check RF with 90° plies degraded per consigna (E2*d, G12*d, nu12=0.0)
    mat_deg = make_material("A", E2=mat_a.E2 * 1e-3, G12=mat_a.G12 * 1e-3, nu12=0.0)
    lam_deg = make_laminate("CrossDeg", "0/90", mat_a, symmetric=True)
    lam_deg.plies[1].material = mat_deg
    clt_deg = core_clt.solve_clt(lam_deg, np.array([200.0, 0.0, 0.0]), np.zeros(3))
    s_ply0 = tuple(float(x) for x in clt_deg.layers[0].sigma_12_sup)
    expected_tw_rf = core_failure.evaluate_rf(
        s_ply0, mat_a, core_models.FailureCriterion.TSAI_WU
    ).rf
    assert math.isclose(pf.r_lpf, expected_tw_rf, rel_tol=1e-9)

    pf_ms = core_failure.run_progressive_failure(
        lam,
        np.array([200.0, 0.0, 0.0]),
        np.zeros(3),
        d=1e-3,
        criterion=core_models.FailureCriterion.MAX_STRESS,
    )
    expected_fiber_rf = mat_a.Xt / s_ply0[0]
    assert math.isclose(pf_ms.r_lpf, expected_fiber_rf, rel_tol=1e-9)


@pytest.mark.tier1
@pytest.mark.f7
def test_t1_f7_04_progressive_failure_monotonic_load_factor(
    make_material, make_laminate, core_failure
):
    mat_a = make_material("A")
    lam = make_laminate("Thick90", "[0/90_4]s", mat_a)
    pf = core_failure.run_progressive_failure(
        lam, np.array([100.0, 0.0, 0.0]), np.zeros(3), d=1e-3
    )
    factors = [s.load_factor for s in pf.steps]
    assert all(b >= a - 1e-12 for a, b in zip(factors, factors[1:]))


@pytest.mark.tier1
@pytest.mark.f7
def test_t1_f7_05_progressive_failure_stops_at_first_fiber_failure(
    make_material, make_laminate, core_failure
):
    mat_a = make_material("A")
    lam = make_laminate("V3", "[0/±45/90]s", mat_a)
    pf = core_failure.run_progressive_failure(
        lam, np.array([200.0, 0.0, 0.0]), np.zeros(3), d=1e-3
    )
    modes = [normalize_text(str(s.mode)) for s in pf.steps]
    assert "fibra" in modes[-1]
    assert all("fibra" not in m for m in modes[:-1])


# =============================================================================
# Tier 2 — Negative, Boundary & Physical Edge Cases (4 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f7
def test_t2_f7_01_progressive_failure_all_matrix_zero_sigma1_terminates(
    make_material, make_laminate, core_failure
):
    mat_a = make_material("A")
    lam = make_laminate("All90", "[90_2]s", mat_a)
    pf = core_failure.run_progressive_failure(
        lam, np.array([0.0, 50.0, 0.0]), np.zeros(3), d=1e-3
    )
    # All plies are 90°, Ny=50 causes sigma1 in 90° plies! Wait:
    # For theta=90°, fiber 1-axis is along global y! So Ny=50 induces sigma1 != 0!
    # To make sigma1 == 0 in all 90° plies, apply Nx=50 (transverse to 90° fiber, sigma2 != 0, sigma1 = nu12*... wait!)
    # Actually under Nx=50 with symmetric [90_2]s, eps_y = -nu_xy * eps_x, and sigma1 = Q11*eps1 + Q12*eps2 = 0 only if pure sigma_x -> local sigma1 = 0!
    # Let's double-check: in unidirectional [90_4] under Nx=50 (uniaxial x), global sigma_x = 50/h, global sigma_y = 0 -> rotated 90° gives sigma_1 = sigma_y = 0, sigma_2 = sigma_x != 0!
    lam90 = make_laminate("All90_x", "[90_2]s", mat_a)
    pf_x = core_failure.run_progressive_failure(
        lam90, np.array([50.0, 0.0, 0.0]), np.zeros(3), d=1e-3
    )
    assert pf_x.terminated_all_matrix_zero_fiber is True
    assert math.isinf(pf_x.r_lpf)
    assert isinstance(pf_x.message, str) and len(pf_x.message) > 0
    assert pf is not None


@pytest.mark.tier2
@pytest.mark.f7
def test_t2_f7_02_progressive_failure_zero_load_safe(make_material, make_laminate, core_failure):
    mat_a = make_material("A")
    lam = make_laminate("V3", "[0/±45/90]s", mat_a)
    pf = core_failure.run_progressive_failure(lam, np.zeros(3), np.zeros(3), d=1e-3)
    assert math.isinf(pf.r_fpf)
    assert math.isinf(pf.r_lpf)


@pytest.mark.tier2
@pytest.mark.f7
def test_t2_f7_03_progressive_failure_immediate_fiber_failure(
    make_material, make_laminate, core_failure
):
    mat_a = make_material("A")
    lam = make_laminate("UD0", "[0_2]s", mat_a)
    pf = core_failure.run_progressive_failure(
        lam, np.array([200.0, 0.0, 0.0]), np.zeros(3), d=1e-3
    )
    assert len(pf.steps) == 1
    assert "fibra" in normalize_text(str(pf.steps[0].mode))
    assert math.isclose(pf.r_fpf, pf.r_lpf, rel_tol=1e-12)
    assert math.isclose(pf.ratio_lpf_fpf, 1.0, rel_tol=1e-12)


@pytest.mark.tier2
@pytest.mark.f7
def test_t2_f7_04_progressive_failure_without_strengths_fails_cleanly(
    make_material, make_laminate, core_failure
):
    mat_v = make_material("V")
    lam = make_laminate("V1", "[0/90]s", mat_v)
    with pytest.raises(ValueError):
        core_failure.run_progressive_failure(
            lam, np.array([100.0, 0.0, 0.0]), np.zeros(3), d=1e-3
        )


# =============================================================================
# Tier 3 — Streamlit AppTest UI Test (1 test)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f7
def test_t3_ui_09_apptest_progressive_failure_v3_and_matrix_only_stop(app_runner):
    at = app_runner()

    preload_case(at, "v3", select_tokens=("validacion", "caso", "tabla 2"))

    lpf_btn = find_widget(
        collect_widgets(at, "button"),
        "fallo progresivo",
        "ejecutar fallo",
        "lpf",
        required=False,
    )
    if lpf_btn is not None:
        lpf_btn.click().run()
        assert not at.exception

    vis = normalize_text(all_main_text(at))
    has_v3_vals = (
        any(t in vis for t in ("1.59", "1,59", "1.60", "1,60"))
        and any(t in vis for t in ("3.01", "3,01", "3.02", "3,02"))
    )
    if lpf_btn is None and not has_v3_vals:
        pytest.fail("Neither progressive failure button nor computed V3 R_FPF/R_LPF values rendered")
    assert has_v3_vals, f"Expected V3 R_FPF (~1.598) and R_LPF (~3.018) in main UI, got: {vis[:400]}"

    # Exercise [90_2]s matrix-only progressive failure UI stop
    seq_w = find_widget(
        collect_widgets(at, "text_input", "text_area"),
        "secuencia",
        "apilamiento",
        "notacion",
        "layup",
        required=True,
    )
    seq_w.input("[90_2]s").run()
    assert not at.exception

    apply_btn = find_widget(
        collect_widgets(at, "button"),
        "aplicar secuencia",
        "aplicar",
        "interpretar",
        "generar",
        required=False,
    )
    if apply_btn is not None:
        apply_btn.click().run()
        assert not at.exception

    lpf_btn2 = find_widget(
        collect_widgets(at, "button"),
        "fallo progresivo",
        "ejecutar fallo",
        "lpf",
        required=False,
    )
    if lpf_btn2 is not None:
        lpf_btn2.click().run()
        assert not at.exception

    vis2 = normalize_text(all_main_text(at))
    assert "matriz" in vis2, f"Expected matrix-failure stop message for [90_2]s, got: {vis2[:400]}"
    assert any(
        t in vis2 for t in ("σ1", "sigma1", "sigma_1", "inf", "∞", "no existe falla")
    ), f"Expected zero-fiber-stress / inf R_LPF explanation for [90_2]s, got: {vis2[:400]}"
