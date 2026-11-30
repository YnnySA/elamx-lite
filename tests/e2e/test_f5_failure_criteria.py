"""Feature F5 E2E Tests: Failure Criteria (Tsai-Wu, MaxStress, Tsai-Hill) & Ties."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    collect_widgets,
    find_widget,
    get_ply_rf,
    normalize_text,
    preload_case,
)


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f5
def test_t1_f5_01_tsai_wu_v3_ply_rfs(
    make_material, make_laminate, core_clt, core_failure, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V3"]
    mat_a = make_material("A")
    lam = make_laminate("V3", ref["layup"], mat_a)
    clt_res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)

    assert_rel_pct(fail_res.r_fpf, ref["r_fpf"], 0.01, "V3 R_FPF")
    crit_nums = sorted(c.ply_index for c in fail_res.critical_plies)
    # 1-based [4, 5] or 0-based [3, 4] — verify exact 2-ply tie on 90° center plies
    assert len(crit_nums) == 2
    assert crit_nums in ([4, 5], [3, 4])

    ply_rfs = [get_ply_rf(p) for p in fail_res.ply_results]
    assert_rel_pct(ply_rfs[0], 3.48355, 0.01, "V3 ply 1 RF")
    assert_rel_pct(ply_rfs[1], 2.37918, 0.01, "V3 ply 2 RF")
    assert_rel_pct(ply_rfs[3], 1.598408, 0.01, "V3 ply 4 RF")


@pytest.mark.tier1
@pytest.mark.f5
def test_t1_f5_02_tsai_wu_caso2_all_12_plies_tied(
    make_material, make_laminate, core_clt, core_failure, ref_caso2_benchmark
):
    from tests.e2e.conftest import assert_rel_pct

    mat_b = make_material("B")
    lam = make_laminate("Caso2", ref_caso2_benchmark["layup"], mat_b)
    clt_res = core_clt.solve_clt(
        lam, np.array(ref_caso2_benchmark["N"]), np.array(ref_caso2_benchmark["M"])
    )
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)

    assert_rel_pct(fail_res.r_fpf, ref_caso2_benchmark["r_fpf"], 0.01, "Caso 2 R_FPF")
    assert len(fail_res.critical_plies) == 12, (
        f"Caso 2 must report ALL 12 tied critical plies without truncation, got {len(fail_res.critical_plies)}"
    )


@pytest.mark.tier1
@pytest.mark.f5
def test_t1_f5_03_max_stress_all_5_submodes(core_models, make_material, core_failure):
    mat = make_material("A")
    crit = core_models.FailureCriterion.MAX_STRESS
    states = [
        ((500.0, 0.0, 0.0), 1500.0 / 500.0),
        ((-600.0, 0.0, 0.0), 1200.0 / 600.0),
        ((0.0, 25.0, 0.0), 50.0 / 25.0),
        ((0.0, -100.0, 0.0), 200.0 / 100.0),
        ((0.0, 0.0, 35.0), 70.0 / 35.0),
    ]
    submodes = set()
    for stress, expected_rf in states:
        res = core_failure.evaluate_rf(stress, mat, crit)
        assert math.isclose(res.rf, expected_rf, rel_tol=1e-12)
        submodes.add(res.submode)
    assert len(submodes) == 5


@pytest.mark.tier1
@pytest.mark.f5
def test_t1_f5_04_tsai_hill_quadrants(core_models, make_material, core_failure):
    mat = make_material("A")
    crit = core_models.FailureCriterion.TSAI_HILL

    # Tension quadrant
    s1, s2, t12 = 400.0, 20.0, 15.0
    q_t = (s1 / mat.Xt) ** 2 - (s1 * s2) / (mat.Xt ** 2) + (s2 / mat.Yt) ** 2 + (t12 / mat.S) ** 2
    res_t = core_failure.evaluate_rf((s1, s2, t12), mat, crit)
    assert math.isclose(res_t.rf, 1.0 / math.sqrt(q_t), rel_tol=1e-10)

    # Compression quadrant
    s1c, s2c, t12c = -400.0, -40.0, 15.0
    q_c = (s1c / mat.Xc) ** 2 - (s1c * s2c) / (mat.Xc ** 2) + (s2c / mat.Yc) ** 2 + (t12c / mat.S) ** 2
    res_c = core_failure.evaluate_rf((s1c, s2c, t12c), mat, crit)
    assert math.isclose(res_c.rf, 1.0 / math.sqrt(q_c), rel_tol=1e-10)


@pytest.mark.tier1
@pytest.mark.f5
def test_t1_f5_05_mixed_criteria_per_ply(core_models, make_material, core_clt, core_failure):
    mat = make_material("A")
    p1 = core_models.Ply(0.0, 0.15, mat, criterion=core_models.FailureCriterion.TSAI_WU)
    p2 = core_models.Ply(90.0, 0.15, mat, criterion=core_models.FailureCriterion.MAX_STRESS)
    lam = core_models.Laminate("MixedCrit", plies=[p1, p2], symmetric=True)
    clt_res = core_clt.solve_clt(lam, np.array([200.0, 50.0, 0.0]), np.zeros(3))
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)

    s_0 = tuple(float(x) for x in clt_res.layers[0].sigma_12_sup)
    s_90 = tuple(float(x) for x in clt_res.layers[1].sigma_12_sup)
    rf_0_expected = core_failure.evaluate_rf(s_0, mat, core_models.FailureCriterion.TSAI_WU).rf
    rf_90_expected = core_failure.evaluate_rf(s_90, mat, core_models.FailureCriterion.MAX_STRESS).rf

    assert math.isclose(get_ply_rf(fail_res.ply_results[0]), rf_0_expected, rel_tol=1e-9)
    assert math.isclose(get_ply_rf(fail_res.ply_results[1]), rf_90_expected, rel_tol=1e-9)


# =============================================================================
# Tier 2 — Negative, Boundary & Physical Edge Cases (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f5
def test_t2_f5_01_evaluate_rf_zero_stress_returns_inf(core_models, make_material, core_failure):
    mat = make_material("A")
    for crit in core_models.FailureCriterion:
        res = core_failure.evaluate_rf((0.0, 0.0, 0.0), mat, crit)
        assert math.isinf(res.rf) and res.rf > 0.0


@pytest.mark.tier2
@pytest.mark.f5
def test_t2_f5_02_evaluate_rf_no_strengths_returns_none(
    core_models, make_material, make_laminate, core_clt, core_failure
):
    mat_v = make_material("V")
    assert core_failure.evaluate_rf((100.0, 10.0, 0.0), mat_v, core_models.FailureCriterion.TSAI_WU) is None

    lam_v1 = make_laminate("V1", "[0/90]s", mat_v)
    clt_res = core_clt.solve_clt(lam_v1, np.array([100.0, 0.0, 0.0]), np.zeros(3))
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam_v1)
    assert fail_res.r_fpf is None or math.isinf(fail_res.r_fpf)


@pytest.mark.tier2
@pytest.mark.f5
def test_t2_f5_03_tie_detection_boundary_rtol(
    make_material, make_laminate, core_clt, core_failure
):
    mat_a = make_material("A")
    lam = make_laminate("CrossPly", "[0/90]s", mat_a)
    clt_res = core_clt.solve_clt(lam, np.array([100.0, 0.0, 0.0]), np.zeros(3))
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
    # Only the two 90° plies are critical (not the 0° plies)
    assert len(fail_res.critical_plies) == 2


@pytest.mark.tier2
@pytest.mark.f5
def test_t2_f5_04_compression_strength_xc_dominance(core_models, make_material, core_failure):
    mat = make_material("A")  # Xt=1500, Xc=1200
    for crit in core_models.FailureCriterion:
        res = core_failure.evaluate_rf((-600.0, 0.0, 0.0), mat, crit)
        assert math.isclose(res.rf, 1200.0 / 600.0, rel_tol=1e-10)


@pytest.mark.tier2
@pytest.mark.f5
def test_t2_f5_05_transverse_compression_yc_dominance(core_models, make_material, core_failure):
    mat = make_material("A")  # Yt=50, Yc=200
    for crit in core_models.FailureCriterion:
        res = core_failure.evaluate_rf((0.0, -100.0, 0.0), mat, crit)
        assert math.isclose(res.rf, 200.0 / 100.0, rel_tol=1e-10)


@pytest.mark.tier2
@pytest.mark.f5
def test_t2_f5_06_tsai_wu_near_zero_quadratic_positive_linear(core_models, make_material, core_failure):
    # Construct stress where F11*s1^2 + F22*s2^2 + 2*F12*s1*s2 -> ~0 and L_tw > 0
    mat = make_material("A", f12_star=-0.9999999999)
    F11 = 1.0 / (mat.Xt * mat.Xc)
    F22 = 1.0 / (mat.Yt * mat.Yc)
    F1 = 1.0 / mat.Xt - 1.0 / mat.Xc
    F2 = 1.0 / mat.Yt - 1.0 / mat.Yc
    s1 = 1.0 / math.sqrt(F11)
    s2 = 1.0 / math.sqrt(F22)
    L_tw = F1 * s1 + F2 * s2
    assert L_tw > 0.0
    res = core_failure.evaluate_rf((s1, s2, 0.0), mat, core_models.FailureCriterion.TSAI_WU)
    assert math.isfinite(res.rf) and res.rf > 0.0
    assert math.isclose(res.rf, 1.0 / L_tw, rel_tol=1e-4)


# =============================================================================
# Tier 3 — Streamlit AppTest UI Test (1 test)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f5
def test_t3_ui_07_apptest_failure_criteria_switch_and_caso2_ties(app_runner):
    at = app_runner()

    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))

    crit_w = find_widget(
        collect_widgets(at, "selectbox", "radio"),
        "criterio",
        "tsai-wu",
        "falla",
        required=True,
    )
    opts = [o for o in crit_w.options if "max" in normalize_text(str(o))]
    assert opts, f"Expected Máxima Tensión option in {crit_w.options}"
    crit_w.select(opts[0]).run()
    assert not at.exception
    vis_max = normalize_text(all_main_text(at))

    crit_w = find_widget(
        collect_widgets(at, "selectbox", "radio"),
        "criterio",
        "tsai-wu",
        "falla",
        required=True,
    )
    tw_opts = [o for o in crit_w.options if "tsai-wu" in normalize_text(str(o))]
    assert tw_opts, f"Expected Tsai-Wu option in {crit_w.options}"
    crit_w.select(tw_opts[0]).run()
    assert not at.exception
    vis_tw = normalize_text(all_main_text(at))

    assert ("rf" in vis_tw) or ("reserva" in vis_tw)
    assert ("1.15" in vis_tw) or ("1,15" in vis_tw), f"Expected Caso 2 Tsai-Wu RF (~1.15) in main UI"
    assert vis_max != vis_tw, "Switching failure criterion from Máxima Tensión to Tsai-Wu must update main UI"
