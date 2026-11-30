"""Tier 3 Cross-Feature Integration & Streamlit AppTest Workflows (F1-F10)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_output_text,
    all_main_text,
    collect_widgets,
    count_mandatory_10_fields,
    extract_qi_metrics,
    find_widget,
    get_eng_block,
    get_kappa_m,
    normalize_text,
    preload_case,
    unwrap_s1_s2_s3,
)
from tests.e2e.conftest import V3_ELAMX, assert_rel_pct, max_consecutive_plies


# =============================================================================
# Core Cross-Feature Integration Pipelines (9 tests)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.f2
@pytest.mark.f3
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f7
def test_t3_int_01_material_edit_laminate_clt_failure_lpf(
    core_models, make_material, make_laminate, core_clt, core_failure
):
    nu_parsed = core_models.safe_parse_float("0,28")
    yt_parsed = core_models.safe_parse_float("45,0")
    mat_edited = make_material("A", nu12=nu_parsed, Yt=yt_parsed)
    lam = make_laminate("EditedV3", "[0/±45/90]s", mat_edited)

    N = np.array([200.0, 0.0, 0.0])
    M = np.zeros(3)
    clt_res = core_clt.solve_clt(lam, N, M)
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
    pf = core_failure.run_progressive_failure(lam, N, M, d=1e-3)

    assert fail_res.r_fpf < 1.5984
    assert math.isclose(pf.r_fpf, fail_res.r_fpf, rel_tol=1e-6)
    assert pf.r_lpf > pf.r_fpf


@pytest.mark.tier3
@pytest.mark.f3
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f6
@pytest.mark.f7
def test_t3_int_02_asymmetric_b_nonzero_full_pipeline(
    make_material, make_laminate, core_clt, core_failure
):
    mat = make_material("A")
    lam = make_laminate("Asym090", "0/90", mat, symmetric=False)
    abd = core_clt.assemble_ABD(lam)
    assert abd.is_asymmetric is True

    ec = core_clt.compute_engineering_constants(abd)
    assert ec.is_asymmetric is True
    wp = get_eng_block(ec, True)
    ex_a_only = 1.0 / (abd.total_thickness * np.linalg.inv(abd.A)[0, 0])
    assert abs(wp.Ex - ex_a_only) > 100.0

    N = np.array([100.0, 0.0, 0.0])
    M = np.zeros(3)
    clt_res = core_clt.solve_clt(lam, N, M)
    assert np.max(np.abs(get_kappa_m(clt_res))) > 1e-3
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
    assert math.isfinite(fail_res.r_fpf) and fail_res.r_fpf > 0.0
    pf = core_failure.run_progressive_failure(lam, N, M, d=1e-3)
    assert pf.r_lpf >= pf.r_fpf


@pytest.mark.tier3
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f7
def test_t3_int_03_total_matrix_failure_sigma1_zero_and_zero_load_guard(
    make_material, make_laminate, core_clt, core_failure
):
    mat_b = make_material("B")
    lam90 = make_laminate("All90", "[90_2]s", mat_b)

    # Zero load path
    clt_zero = core_clt.solve_clt(lam90, np.zeros(3), np.zeros(3))
    fail_zero = core_failure.evaluate_laminate_failure(clt_zero, lam90)
    assert math.isinf(fail_zero.r_fpf)

    # Pure transverse load relative to 90° fibers (Nx=100 -> sigma1 = 0)
    pf = core_failure.run_progressive_failure(
        lam90, np.array([100.0, 0.0, 0.0]), np.zeros(3), d=1e-3
    )
    assert pf.terminated_all_matrix_zero_fiber is True
    assert math.isinf(pf.r_lpf)


@pytest.mark.tier3
@pytest.mark.f3
@pytest.mark.f4
@pytest.mark.f5
def test_t3_int_04_mixed_bc_usestrain_clt_and_failure(
    make_material, make_laminate, core_clt, core_failure
):
    mat = make_material("A")
    lam = make_laminate("Cross", "[0/90]s", mat)
    abd = core_clt.assemble_ABD(lam)

    mask = [True, False, False, False, False, False]
    vals = np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0])
    clt_mixed = core_clt.solve_clt(
        lam, np.zeros(3), np.zeros(3), prescribed_strain_mask=mask, prescribed_strain_vals=vals
    )
    recovered_NM = abd.ABD @ np.concatenate([clt_mixed.eps0, clt_mixed.kappa])
    clt_direct = core_clt.solve_clt(lam, recovered_NM[:3], recovered_NM[3:])

    assert np.allclose(clt_mixed.eps0, clt_direct.eps0, rtol=1e-9, atol=1e-12)
    rf_mixed = core_failure.evaluate_laminate_failure(clt_mixed, lam).r_fpf
    rf_direct = core_failure.evaluate_laminate_failure(clt_direct, lam).r_fpf
    assert math.isclose(rf_mixed, rf_direct, rel_tol=1e-9)


@pytest.mark.tier3
@pytest.mark.f4
@pytest.mark.f7
@pytest.mark.f8
@pytest.mark.f10
def test_t3_int_05_inverse_design_lpf_elamx_roundtrip_clt_match(
    core_models, core_inverse, core_elamx_io, core_clt, core_failure, make_material, ref_design_cases
):
    mat_b = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat_b,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
    )
    inv_res = core_inverse.run_inverse_design(cfg)
    assert count_mandatory_10_fields(inv_res.mandatory_10_fields) == 10

    lc = core_models.LoadCase(name="Caso2Opt", N=np.array(c2["N"]), M=np.array(c2["M"]))
    xml_str = core_elamx_io.export_elamx([mat_b], [inv_res.optimal.laminate], [lc])
    reloaded = core_elamx_io.load_elamx(xml_str.encode("utf-8"))

    lam_rt = reloaded.laminates[0]
    lc_rt = reloaded.load_cases[0]
    clt_rt = core_clt.solve_clt(lam_rt, lc_rt.N, lc_rt.M)
    pf_rt = core_failure.run_progressive_failure(lam_rt, lc_rt.N, lc_rt.M, d=1e-3)

    assert np.allclose(clt_rt.eps0, inv_res.optimal.clt_result.eps0, rtol=1e-9)
    assert math.isclose(pf_rt.r_fpf, 1.150449, rel_tol=1e-4)
    assert math.isclose(pf_rt.r_lpf, 6.0015, rel_tol=1e-3)


@pytest.mark.tier3
@pytest.mark.f7
@pytest.mark.f8
@pytest.mark.f9
def test_t3_int_06_inverse_paso5_redistribution_lpf_and_sec5(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat_a = make_material("A")
    c1 = ref_design_cases[1]
    cfg = core_inverse.InverseDesignConfig(
        material=mat_a,
        N=np.array(c1["N"]),
        M=np.array(c1["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c1["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    assert len(res.redistribution_log) >= 1
    assert max_consecutive_plies([p.angle for p in res.optimal.laminate.expanded_plies()]) <= 4
    qi = extract_qi_metrics(res.quasi_isotropic_comparison)
    assert qi["n_qi"] >= len(res.optimal.laminate.expanded_plies())
    assert len(unwrap_s1_s2_s3(res.s1_s2_s3_comparison)) == 3
    assert res.optimal.r_lpf >= res.optimal.r_fpf >= 1.0


@pytest.mark.tier3
@pytest.mark.f4
@pytest.mark.f8
@pytest.mark.f9
def test_t3_int_07_balanced_vs_unbalanced_sec55_clt_coupling(
    core_models, core_inverse, core_clt, make_material, ref_design_cases
):
    mat_b = make_material("B")
    c5 = ref_design_cases[5]
    req = core_models.DesignRequirements(r_min=1.0, max_eps0=c5["max_eps0"])
    bal = core_inverse.run_inverse_design(
        core_inverse.InverseDesignConfig(mat_b, np.array(c5["N"]), np.array(c5["M"]), req, balanced=True)
    )
    unbal = core_inverse.run_inverse_design(
        core_inverse.InverseDesignConfig(mat_b, np.array(c5["N"]), np.array(c5["M"]), req, balanced=False)
    )
    abd_b = core_clt.assemble_ABD(bal.optimal.laminate)
    abd_u = core_clt.assemble_ABD(unbal.optimal.laminate)
    assert abs(float(abd_b.A[0, 2])) < 1e-8
    assert abs(float(abd_u.A[0, 2])) > 1000.0
    assert len(unbal.optimal.laminate.expanded_plies()) < len(bal.optimal.laminate.expanded_plies())


@pytest.mark.tier3
@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f4
@pytest.mark.f5
def test_t3_int_08_material_v_no_strengths_v1_v2_validation(
    make_material, make_laminate, core_clt, core_failure, ref_validation_cases
):
    mat_v = make_material("V")
    assert mat_v.has_strengths is False
    for key in ("V1", "V2"):
        ref = ref_validation_cases[key]
        lam = make_laminate(key, ref["layup"], mat_v)
        clt_res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))
        ec = core_clt.compute_engineering_constants(core_clt.assemble_ABD(lam))
        fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
        assert fail_res.r_fpf is None or math.isinf(fail_res.r_fpf)
        assert_rel_pct(get_eng_block(ec, True).Ex, ref["Ex_mpa"], 0.01, f"{key} Ex")


@pytest.mark.tier3
@pytest.mark.f3
@pytest.mark.f5
def test_t3_int_09_multi_criterion_per_ply_and_tie_reporting(
    core_models, make_material, core_clt, core_failure
):
    mat = make_material("A")
    plies = [
        core_models.Ply(0.0, 0.15, mat, criterion=core_models.FailureCriterion.TSAI_WU),
        core_models.Ply(45.0, 0.15, mat, criterion=core_models.FailureCriterion.MAX_STRESS),
        core_models.Ply(-45.0, 0.15, mat, criterion=core_models.FailureCriterion.TSAI_HILL),
        core_models.Ply(90.0, 0.15, mat, criterion=core_models.FailureCriterion.TSAI_WU),
    ]
    lam = core_models.Laminate("MultiCrit", plies=plies, symmetric=True)
    clt_res = core_clt.solve_clt(lam, np.array([200.0, 0.0, 0.0]), np.zeros(3))
    fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
    assert len(fail_res.critical_plies) == 2

    # All-0° symmetric laminate under Nx=200 ties all 4 plies
    lam0 = core_models.Laminate(
        "All0",
        plies=[core_models.Ply(0.0, 0.15, mat) for _ in range(2)],
        symmetric=True,
    )
    clt0 = core_clt.solve_clt(lam0, np.array([200.0, 0.0, 0.0]), np.zeros(3))
    fail0 = core_failure.evaluate_laminate_failure(clt0, lam0)
    assert len(fail0.critical_plies) == 4


# =============================================================================
# Streamlit AppTest Cross-Feature UI Workflows (5 tests)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f2
@pytest.mark.f3
@pytest.mark.f4
def test_t3_int_10_apptest_material_edit_propagates_to_clt(app_runner):
    at = app_runner()
    preload_case(at, "v3", select_tokens=("validacion", "caso", "tabla 2"))
    out_before = normalize_text(all_main_output_text(at))
    assert out_before, "Expected populated CLT/stiffness output in main area after preloading V3"

    all_inputs = collect_widgets(at, "text_input", "number_input")
    e1_w = find_widget(all_inputs, "e1", "e₁", required=True)
    if hasattr(e1_w, "input"):
        e1_w.input("280").run()
    else:
        e1_w.set_value(280.0).run()
    assert not at.exception

    apply_btn = find_widget(
        collect_widgets(at, "button"),
        "aplicar material",
        "guardar material",
        "actualizar material",
        "aplicar cambios",
        "guardar",
        "actualizar",
        required=False,
    )
    if apply_btn is not None:
        apply_btn.click().run()
        assert not at.exception

    main_block = getattr(at, "main", at)
    calc_btn = find_widget(
        collect_widgets(main_block, "button"),
        "calcular fuerzas",
        "calcular clt",
        "calcular",
        required=False,
    )
    if calc_btn is not None:
        calc_btn.click().run()
        assert not at.exception

    out_after = normalize_text(all_main_output_text(at))
    assert out_after, "Expected non-empty computed output in main area after editing E1=280"
    assert any(t in out_after for t in ("abd", "gpa", "rf", "ε", "e1")), (
        f"Expected domain CLT/stiffness/RF output terms in main area, got: {out_after[:400]}"
    )
    assert out_after != out_before, (
        "Editing E1=280 must propagate and update non-input main-area CLT/stiffness/RF outputs"
    )


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f3
@pytest.mark.f4
@pytest.mark.f5
def test_t3_int_11_apptest_material_laminate_force_calc_workflow(app_runner):
    at = app_runner()

    preload_case(at, "v3", select_tokens=("validacion", "caso", "tabla 2"))

    all_inputs = collect_widgets(at, "text_input", "number_input")
    nx_w = find_widget(all_inputs, "nx", "n_x", "nₓ", required=True)
    if hasattr(nx_w, "input"):
        nx_w.input("200,0").run()
    else:
        nx_w.set_value(200.0).run()
    assert not at.exception

    calc_btn = find_widget(
        collect_widgets(at, "button"),
        "calcular fuerzas",
        "calcular clt",
        "calcular",
        required=False,
    )
    if calc_btn is not None:
        calc_btn.click().run()
        assert not at.exception

    vis = normalize_text(all_main_text(at))
    assert "abd" in vis
    assert "rf" in vis or "reserva" in vis
    assert any(t in vis for t in ("1.59", "1,59", "1.60", "1,60")), (
        f"Expected V3 R_FPF (~1.598) in main UI for Nx=200,0, got: {vis[:400]}"
    )


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f1
@pytest.mark.f6
@pytest.mark.f7
def test_t3_int_12_apptest_eng_constants_and_progressive_failure_views(app_runner):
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
    has_ec = any(t in vis for t in ("54.07", "54,07", "54068", "89.74", "89,74"))
    has_lpf = (
        any(t in vis for t in ("1.59", "1,59", "1.60", "1,60"))
        and any(t in vis for t in ("3.01", "3,01", "3.02", "3,02"))
    )
    if lpf_btn is None and not has_lpf:
        pytest.fail("Neither progressive failure button nor computed V3 FPF/LPF values found")
    assert has_ec, f"Expected V3 effective moduli (Ex~54.07 / Exf~89.74 GPa) in main UI, got: {vis[:400]}"
    assert has_lpf, f"Expected V3 R_FPF (~1.598) and R_LPF (~3.018) in main UI, got: {vis[:400]}"


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f1
@pytest.mark.f8
@pytest.mark.f9
def test_t3_int_13_apptest_inverse_design_and_sec5_views(app_runner):
    at = app_runner()
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))

    inv_btn = find_widget(
        collect_widgets(at, "button"),
        "diseno inverso",
        "calcular diseno",
        "buscar laminado",
        "optimizar",
        "ejecutar diseno",
        required=True,
    )
    inv_btn.click().run()
    assert not at.exception

    vis = normalize_text(all_main_text(at))
    assert "12" in vis
    assert ("1.15" in vis) or ("1,15" in vis)
    assert ("s1" in vis) and ("s2" in vis) and ("s3" in vis)


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f1
@pytest.mark.f4
@pytest.mark.f10
def test_t3_int_14_apptest_elamx_import_and_export_controls(app_runner, core_elamx_io):
    at = app_runner()
    # Verify sidebar/UI exposes .elamx import/export controls and round-trip works cleanly
    uploaders = collect_widgets(at, "file_uploader") + collect_widgets(
        getattr(at, "sidebar", None), "file_uploader"
    )
    downloads = collect_widgets(at, "download_button") + collect_widgets(
        getattr(at, "sidebar", None), "download_button"
    )
    assert uploaders, "Expected .elamx file_uploader control in Streamlit UI"
    assert downloads, "Expected .elamx download_button control in Streamlit UI"

    data = core_elamx_io.load_elamx(V3_ELAMX)
    xml_out = core_elamx_io.export_elamx(data.materials, data.laminates, data.load_cases)
    assert "<elamx" in xml_out
