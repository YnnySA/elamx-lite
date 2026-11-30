"""Feature F4 E2E Tests: CLT Engine ([Q], [Qbar], [ABD], {eps0, kappa}, Forces)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    collect_widgets,
    find_widget,
    get_kappa_m,
    normalize_text,
    preload_case,
)


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (8 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_01_compute_q_orthotropic(make_material, core_clt):
    for key in ("V", "A", "B"):
        mat = make_material(key)
        Q = core_clt.compute_Q(mat)
        assert Q.shape == (3, 3)
        delta = 1.0 - (mat.nu12 ** 2) * (mat.E2 / mat.E1)
        assert math.isclose(Q[0, 0], mat.E1 / delta, rel_tol=1e-12)
        assert math.isclose(Q[0, 1], mat.nu12 * mat.E2 / delta, rel_tol=1e-12)
        assert math.isclose(Q[1, 0], Q[0, 1], rel_tol=1e-12)
        assert math.isclose(Q[1, 1], mat.E2 / delta, rel_tol=1e-12)
        assert math.isclose(Q[2, 2], mat.G12, rel_tol=1e-12)
        assert abs(Q[0, 2]) < 1e-12 and abs(Q[1, 2]) < 1e-12


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_02_compute_qbar_angles_and_symmetry(make_material, core_clt):
    mat = make_material("A")
    Q = core_clt.compute_Q(mat)
    Q0 = core_clt.compute_Qbar(Q, 0.0)
    Q90 = core_clt.compute_Qbar(Q, 90.0)
    Qp45 = core_clt.compute_Qbar(Q, 45.0)
    Qm45 = core_clt.compute_Qbar(Q, -45.0)
    Q30 = core_clt.compute_Qbar(Q, 30.0)

    assert np.allclose(Q0, Q, rtol=1e-12, atol=1e-9)
    assert math.isclose(Q90[0, 0], Q[1, 1], rel_tol=1e-12)
    assert math.isclose(Q90[1, 1], Q[0, 0], rel_tol=1e-12)
    assert math.isclose(Qm45[0, 2], -Qp45[0, 2], rel_tol=1e-12)
    assert math.isclose(Qm45[1, 2], -Qp45[1, 2], rel_tol=1e-12)
    assert np.allclose(Q30, Q30.T, rtol=1e-12, atol=1e-9)


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_03_assemble_abd_z_coordinates_convention(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    v1_ref = ref_validation_cases["V1"]
    mat_v = make_material("V")
    lam_v1 = make_laminate("V1", v1_ref["layup"], mat_v)
    abd_v1 = core_clt.assemble_ABD(lam_v1)

    assert math.isclose(abd_v1.total_thickness, 0.80, rel_tol=1e-12)
    assert np.allclose(abd_v1.z_sup, [0.40, 0.20, 0.00, -0.20], atol=1e-12)
    assert np.allclose(abd_v1.z_inf, [0.20, 0.00, -0.20, -0.40], atol=1e-12)
    assert np.allclose(abd_v1.z_mid, [0.30, 0.10, -0.10, -0.30], atol=1e-12)


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_04_assemble_abd_matrices_v1_v2_v3_caso2(
    make_material, make_laminate, core_clt, ref_validation_cases, ref_caso2_benchmark
):
    from tests.e2e.conftest import assert_rel_pct

    cases = [
        ("V1", ref_validation_cases["V1"]),
        ("V2", ref_validation_cases["V2"]),
        ("V3", ref_validation_cases["V3"]),
        ("Caso2", ref_caso2_benchmark),
    ]
    for name, ref in cases:
        mat = make_material(ref["material"])
        lam = make_laminate(name, ref["layup"], mat)
        abd = core_clt.assemble_ABD(lam)
        assert abd.is_asymmetric is False
        assert np.max(np.abs(abd.B)) < 1e-8
        assert_rel_pct(float(abd.A[0, 0]), ref["A11"], 0.01, f"{name} A11")
        assert_rel_pct(float(abd.A[0, 1]), ref["A12"], 0.01, f"{name} A12")
        assert_rel_pct(float(abd.A[1, 1]), ref["A22"], 0.01, f"{name} A22")
        assert_rel_pct(float(abd.A[2, 2]), ref["A66"], 0.01, f"{name} A66")
        assert_rel_pct(float(abd.D[0, 0]), ref["D11"], 0.01, f"{name} D11")
        assert_rel_pct(float(abd.D[0, 1]), ref["D12"], 0.01, f"{name} D12")
        assert_rel_pct(float(abd.D[1, 1]), ref["D22"], 0.01, f"{name} D22")
        assert_rel_pct(float(abd.D[2, 2]), ref["D66"], 0.01, f"{name} D66")
        if "D16" in ref:
            assert_rel_pct(float(abd.D[0, 2]), ref["D16"], 0.01, f"{name} D16")
            assert_rel_pct(float(abd.D[1, 2]), ref["D26"], 0.01, f"{name} D26")


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_05_solve_clt_v1_membrane(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V1"]
    mat_v = make_material("V")
    lam = make_laminate("V1", ref["layup"], mat_v)
    res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))

    assert_rel_pct(float(res.eps0[0]), ref["eps0"][0], 0.01, "V1 epsx0")
    assert_rel_pct(float(res.eps0[1]), ref["eps0"][1], 0.01, "V1 epsy0")
    assert abs(float(res.eps0[2])) < 1e-12
    assert np.max(np.abs(get_kappa_m(res))) < 1e-12

    layer_0 = res.layers[0]
    layer_90 = res.layers[1]
    s_sup_0 = np.asarray(layer_0.sigma_12_sup, dtype=float)
    s_sup_90 = np.asarray(layer_90.sigma_12_sup, dtype=float)
    assert_rel_pct(float(s_sup_0[0]), 238.188, 0.01, "V1 L1 sigma1")
    assert_rel_pct(float(s_sup_0[1]), 3.23393, 0.01, "V1 L1 sigma2")
    assert_rel_pct(float(s_sup_90[0]), -3.23393, 0.01, "V1 L2 sigma1")
    assert_rel_pct(float(s_sup_90[1]), 11.8124, 0.01, "V1 L2 sigma2")


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_06_solve_clt_v2_pure_bending(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V2"]
    mat_v = make_material("V")
    lam = make_laminate("V2", ref["layup"], mat_v)
    res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))

    assert np.max(np.abs(res.eps0)) < 1e-12
    km = get_kappa_m(res)
    for i, lbl in enumerate(("kx", "ky", "kxy")):
        assert_rel_pct(float(km[i]), ref["kappa_m"][i], 0.01, f"V2 {lbl}")

    # Layer 1 top surface and Layer 3 bottom surface (at midplane z=0)
    s1_sup = np.asarray(res.layers[0].sigma_12_sup, dtype=float)
    assert_rel_pct(float(s1_sup[0]), 281.848, 0.01, "V2 L1 sup sigma1")
    assert_rel_pct(float(s1_sup[1]), -3.73202, 0.01, "V2 L1 sup sigma2")
    assert_rel_pct(float(s1_sup[2]), -1.92871, 0.01, "V2 L1 sup tau12")
    s3_inf = np.asarray(res.layers[2].sigma_12_inf, dtype=float)
    assert np.max(np.abs(s3_inf)) < 1e-10


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_07_solve_clt_v3_quasi_isotropic(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V3"]
    mat_a = make_material("A")
    lam = make_laminate("V3", ref["layup"], mat_a)
    res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))

    assert_rel_pct(float(res.eps0[0]), ref["eps0"][0], 0.01, "V3 epsx0")
    assert_rel_pct(float(res.eps0[1]), ref["eps0"][1], 0.01, "V3 epsy0")
    assert abs(float(res.eps0[2])) < 1e-12
    assert np.max(np.abs(get_kappa_m(res))) < 1e-12


@pytest.mark.tier1
@pytest.mark.f4
def test_t1_f4_08_solve_clt_mixed_boundary_conditions(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    ref = ref_validation_cases["V1"]
    mat_v = make_material("V")
    lam = make_laminate("V1", ref["layup"], mat_v)
    abd = core_clt.assemble_ABD(lam)

    mask = [True, False, False, False, False, False]
    vals = np.array([ref["eps0"][0], 0.0, 0.0, 0.0, 0.0, 0.0])
    res = core_clt.solve_clt(
        lam,
        np.zeros(3),
        np.zeros(3),
        prescribed_strain_mask=mask,
        prescribed_strain_vals=vals,
    )
    assert math.isclose(float(res.eps0[1]), ref["eps0"][1], rel_tol=1e-6)
    recovered_NM = abd.ABD @ np.concatenate([res.eps0, res.kappa])
    assert math.isclose(float(recovered_NM[0]), 100.0, rel_tol=1e-5)
    assert np.max(np.abs(recovered_NM[1:])) < 1e-6


# =============================================================================
# Tier 2 — Negative, Boundary & Physical Edge Cases (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f4
def test_t2_f4_01_solve_clt_zero_load_nm_zero(make_material, make_laminate, core_clt):
    mat_a = make_material("A")
    lam = make_laminate("V3", "[0/±45/90]s", mat_a)
    res = core_clt.solve_clt(lam, np.zeros(3), np.zeros(3))
    assert np.allclose(res.eps0, 0.0, atol=1e-14)
    assert np.allclose(res.kappa, 0.0, atol=1e-14)
    for layer in res.layers:
        assert np.allclose(layer.sigma_12_sup, 0.0, atol=1e-12)
        assert np.allclose(layer.sigma_12_inf, 0.0, atol=1e-12)


@pytest.mark.tier2
@pytest.mark.f4
def test_t2_f4_02_solve_clt_asymmetric_b_nonzero(make_material, make_laminate, core_clt):
    mat_a = make_material("A")
    lam = make_laminate("Asym090", "0/90", mat_a, symmetric=False)
    abd = core_clt.assemble_ABD(lam)
    assert abd.is_asymmetric is True
    assert np.max(np.abs(abd.B)) > 1e3

    N = np.array([100.0, 0.0, 0.0])
    M = np.zeros(3)
    res = core_clt.solve_clt(lam, N, M)
    km = get_kappa_m(res)
    assert np.max(np.abs(km)) > 1e-3, "Asymmetric [0/90] under Nx must exhibit bending-extension coupling"

    direct = np.linalg.solve(abd.ABD, np.concatenate([N, M]))
    assert np.allclose(res.eps0, direct[:3], rtol=1e-9, atol=1e-12)
    assert np.allclose(res.kappa, direct[3:], rtol=1e-9, atol=1e-12)


@pytest.mark.tier2
@pytest.mark.f4
def test_t2_f4_03_assemble_abd_singular_handling(core_models, make_material, make_laminate, core_clt):
    mat_a = make_material("A")
    lam = make_laminate("V1", "[0/90]s", mat_a)
    # Invalid mask shape/length in mixed BC must raise clean ValueError
    with pytest.raises(ValueError):
        core_clt.solve_clt(
            lam,
            np.zeros(3),
            np.zeros(3),
            prescribed_strain_mask=[True, False],
            prescribed_strain_vals=np.zeros(6),
        )


@pytest.mark.tier2
@pytest.mark.f4
def test_t2_f4_04_solve_clt_pure_shear_and_torsion(make_material, make_laminate, core_clt):
    mat_a = make_material("A")
    lam = make_laminate("V3", "[0/±45/90]s", mat_a)

    res_shear = core_clt.solve_clt(lam, np.array([0.0, 0.0, 100.0]), np.zeros(3))
    assert abs(res_shear.eps0[0]) < 1e-12 and abs(res_shear.eps0[1]) < 1e-12
    assert abs(res_shear.eps0[2]) > 1e-4

    res_torsion = core_clt.solve_clt(lam, np.zeros(3), np.array([0.0, 0.0, 50.0]))
    assert np.max(np.abs(res_torsion.eps0)) < 1e-12
    assert abs(get_kappa_m(res_torsion)[2]) > 1.0


@pytest.mark.tier2
@pytest.mark.f4
def test_t2_f4_05_solve_clt_all_strains_prescribed_reciprocity(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    ref = ref_validation_cases["V2"]
    mat_v = make_material("V")
    lam = make_laminate("V2", ref["layup"], mat_v)
    abd = core_clt.assemble_ABD(lam)

    prescribed = np.array([0.0, 0.0, 0.0, *(np.array(ref["kappa_m"]) / 1000.0)])
    res = core_clt.solve_clt(
        lam,
        np.zeros(3),
        np.zeros(3),
        prescribed_strain_mask=[True] * 6,
        prescribed_strain_vals=prescribed,
    )
    recovered_NM = abd.ABD @ np.concatenate([res.eps0, res.kappa])
    assert np.allclose(recovered_NM, [0.0, 0.0, 0.0, 50.0, 0.0, 0.0], atol=1e-6)


@pytest.mark.tier2
@pytest.mark.f4
def test_t2_f4_06_z_sup_greater_than_z_inf_with_invert_z(make_material, make_laminate, core_clt):
    mat_a = make_material("A")
    for inv in (False, True):
        lam = make_laminate("InvTest", "0/45/90", mat_a, symmetric=False, invert_z=inv)
        abd = core_clt.assemble_ABD(lam)
        assert math.isclose(float(abd.z_sup[0]), abd.total_thickness / 2.0, rel_tol=1e-12)
        assert math.isclose(float(abd.z_inf[-1]), -abd.total_thickness / 2.0, rel_tol=1e-12)
        assert np.all(abd.z_sup > abd.z_inf)


# =============================================================================
# Tier 3 — Streamlit AppTest UI Tests (2 tests)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f4
def test_t3_ui_05_apptest_force_calc_v1_and_zero_load(app_runner):
    at = app_runner()

    preload_case(at, "v1", select_tokens=("validacion", "caso", "tabla 2"))
    vis_v1 = normalize_text(all_main_text(at))
    assert "abd" in vis_v1 or "deformacion" in vis_v1

    all_num = collect_widgets(at, "number_input", "text_input")
    nx_w = find_widget(all_num, "nx", "n_x", "nₓ", required=True)
    if hasattr(nx_w, "input"):
        nx_w.input("0").run()
    else:
        nx_w.set_value(0.0).run()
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

    assert not at.error
    vis_zero = normalize_text(all_main_text(at))
    assert vis_zero != vis_v1, "Setting Nx=0 after V1 preload must update main-area CLT output"


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f4
@pytest.mark.f6
def test_t3_ui_06_apptest_asymmetric_b_nonzero_warning(app_runner):
    at = app_runner()

    all_checks = collect_widgets(at, "checkbox", "toggle")
    sym_w = find_widget(all_checks, "simetrico", "simetria", required=False)
    if sym_w is not None and getattr(sym_w, "value", False):
        sym_w.set_value(False).run()
        assert not at.exception

    all_texts = collect_widgets(at, "text_input", "text_area")
    seq_w = find_widget(all_texts, "secuencia", "apilamiento", "notacion", "layup", required=True)
    seq_w.input("0/90").run()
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

    # Unconditionally verify asymmetric [B] != 0 warning/notice in main area
    vis = normalize_text(all_main_text(at))
    assert (
        ("asimetric" in vis)
        or ("b ≠ 0" in vis)
        or ("b != 0" in vis)
        or ("acoplamiento membrana" in vis)
        or bool(at.warning)
    ), f"Expected asymmetric [B] != 0 warning in main UI for [0/90], got: {vis[:400]}"
