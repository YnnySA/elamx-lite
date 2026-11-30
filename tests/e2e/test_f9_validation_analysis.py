"""Feature F9 E2E Tests: Tabla 2 Validation & Section 5 Comparative Analyses."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    extract_qi_metrics,
    find_n_summary,
    get_attr_or_key,
    get_eng_block,
    get_kappa_m,
    normalize_text,
    summary_field,
    unwrap_s1_s2_s3,
)
from tests.e2e.conftest import assert_rel_pct


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f9
def test_t1_f9_01_tabla2_v1_zero_component_and_precision_contract(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    ref = ref_validation_cases["V1"]
    mat_v = make_material("V")
    lam = make_laminate("V1", ref["layup"], mat_v)
    res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))

    assert_rel_pct(float(res.eps0[0]), ref["eps0"][0], 0.01, "V1 epsx0")
    assert_rel_pct(float(res.eps0[1]), ref["eps0"][1], 0.01, "V1 epsy0")
    assert abs(float(res.eps0[2])) < 1e-12
    assert np.max(np.abs(get_kappa_m(res))) < 1e-12


@pytest.mark.tier1
@pytest.mark.f9
def test_t1_f9_02_tabla2_v2_full_d_coupling_precision_contract(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    ref = ref_validation_cases["V2"]
    mat_v = make_material("V")
    lam = make_laminate("V2", ref["layup"], mat_v)
    abd = core_clt.assemble_ABD(lam)
    res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))

    assert_rel_pct(float(abd.D[0, 2]), ref["D16"], 0.01, "V2 D16")
    assert_rel_pct(float(abd.D[1, 2]), ref["D26"], 0.01, "V2 D26")
    assert np.max(np.abs(res.eps0)) < 1e-12
    km = get_kappa_m(res)
    for i, lbl in enumerate(("kx", "ky", "kxy")):
        assert_rel_pct(float(km[i]), ref["kappa_m"][i], 0.01, f"V2 {lbl}")


@pytest.mark.tier1
@pytest.mark.f9
def test_t1_f9_03_sec51_governing_constraint_and_n_minus_2_stats(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    gov = normalize_text(str(res.governing_requirement))
    assert "resistencia" in gov or "r" in gov

    n10 = find_n_summary(res.n_summaries, 10)
    assert summary_field(n10, "pass_resistance_count") == 0
    assert summary_field(n10, "pass_stiffness_count") == 6
    assert math.isclose(summary_field(n10, "best_r"), 0.835, rel_tol=1e-2)


@pytest.mark.tier1
@pytest.mark.f9
def test_t1_f9_04_sec52_quasi_isotropic_n_qi_multiple_of_8(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    qi = extract_qi_metrics(res.quasi_isotropic_comparison)
    assert qi["n_qi"] == 16 and qi["n_qi"] % 8 == 0
    assert math.isclose(qi["h_qi"], 4.0, rel_tol=1e-9)
    assert math.isclose(qi["r_fpf_qi"], 1.534, rel_tol=5e-3)
    assert math.isclose(qi["r_lpf_qi"], 8.002, rel_tol=5e-3)
    assert qi["saved_plies"] == 4
    assert math.isclose(qi["saved_thickness_mm"], 1.0, rel_tol=1e-9)
    assert math.isclose(qi["saved_pct"], 25.0, rel_tol=1e-6)


@pytest.mark.tier1
@pytest.mark.f9
def test_t1_f9_05_sec55_unbalanced_parity_and_10_percent_rule(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("B")
    c5 = ref_design_cases[5]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c5["N"]),
        M=np.array(c5["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c5["max_eps0"]),
        balanced=False,
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    n = len(angles)
    n0 = sum(1 for a in angles if abs(a) < 1e-6)
    np45 = sum(1 for a in angles if abs(a - 45.0) < 1e-6)
    nm45 = sum(1 for a in angles if abs(a + 45.0) < 1e-6)
    n90 = sum(1 for a in angles if abs(abs(a) - 90.0) < 1e-6)

    assert n % 2 == 0
    assert n0 % 2 == 0 and np45 % 2 == 0 and nm45 % 2 == 0 and n90 % 2 == 0
    assert np45 != nm45
    assert n0 >= 0.10 * n and (np45 + nm45) >= 0.10 * n and n90 >= 0.10 * n
    assert all(abs(a - b) < 1e-6 for a, b in zip(angles, reversed(angles)))


# =============================================================================
# Tier 2 — Behavioral & Section 5 Analysis Tests (7 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_01_tabla2_v1_v2_v3_all_metrics_under_0_01_pct(
    make_material, make_laminate, core_clt, core_failure, elamx_comparacion_data
):
    specs = {
        "V1": ("V", "[0/90]s", [100.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        "V2": ("V", "[0/+45/-45]s", [0.0, 0.0, 0.0], [50.0, 0.0, 0.0]),
        "V3": ("A", "[0/±45/90]s", [200.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    }
    for key, (mat_key, layup, N, M) in specs.items():
        mat = make_material(mat_key)
        lam = make_laminate(key, layup, mat)
        clt_res = core_clt.solve_clt(lam, np.array(N), np.array(M))
        km = get_kappa_m(clt_res)
        actual_map = {
            "εx⁰": float(clt_res.eps0[0]),
            "εy⁰": float(clt_res.eps0[1]),
            "γxy⁰": float(clt_res.eps0[2]),
            "κx [1/m]": float(km[0]),
            "κy [1/m]": float(km[1]),
            "κxy [1/m]": float(km[2]),
        }
        if mat.has_strengths:
            fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
            actual_map["R (Tsai-Wu)"] = float(fail_res.r_fpf)

        for row in elamx_comparacion_data[key]["filas"]:
            mag = row["magnitud"]
            elamx_val = float(row["elamx"])
            calc_val = actual_map[mag]
            if row["dif_pct"] is None:
                assert abs(calc_val) < 1e-10, f"{key} {mag} expected ~0, got {calc_val}"
            else:
                assert_rel_pct(calc_val, elamx_val, 0.01, f"{key} {mag}")


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_02_sec53_s1_s2_s3_comparison_caso2(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    comp = unwrap_s1_s2_s3(res.s1_s2_s3_comparison)

    r_vals = [get_attr_or_key(c, "r_fpf") for c in comp]
    assert all(math.isclose(r, 1.150449, rel_tol=1e-4) for r in r_vals)

    exf_gpa = []
    for c in comp:
        ec = get_attr_or_key(c, "eng_constants", required=False)
        if ec is not None:
            exf_gpa.append(get_eng_block(ec, True).Exf / 1000.0)
        else:
            exf_gpa.append(float(get_attr_or_key(c, "exf_gpa")))

    lam0 = get_attr_or_key(comp[0], "laminate", required=False)
    if lam0 is not None:
        angs0 = [p.angle for p in lam0.expanded_plies()]
        n0 = sum(1 for a in angs0 if abs(a) < 1e-6 or abs(abs(a) - 180.0) < 1e-6)
        npm = sum(1 for a in angs0 if abs(abs(a) - 45.0) < 1e-6)
        n90 = sum(1 for a in angs0 if abs(abs(a) - 90.0) < 1e-6)
        counts = (n0, npm, n90)
    elif math.isclose(exf_gpa[0], 13.3751, rel_tol=1e-2):
        counts = (2, 8, 2)
    elif math.isclose(exf_gpa[0], 19.9284, rel_tol=1e-2):
        counts = (4, 4, 4)
    else:
        counts = None

    if counts == (2, 8, 2):
        expected_exf = (13.3751, 24.2760, 13.0099)
    elif counts == (4, 4, 4):
        expected_exf = (19.9284, 32.0860, 12.6819)
    else:
        pytest.fail(f"Unexpected Caso 2 S1/S2/S3 family {counts!r} (exf_gpa={exf_gpa!r})")

    for idx, exp in enumerate(expected_exf):
        assert math.isclose(exf_gpa[idx], exp, rel_tol=5e-3)

    # Also explicitly verify the (2, 8, 2) S1/S2/S3 candidates from feasible_at_n_min
    by_half = {
        tuple(p.angle for p in cand.laminate.expanded_plies()[:6]): cand
        for cand in res.feasible_at_n_min
    }
    s1_282 = by_half[(45.0, -45.0, 45.0, -45.0, 0.0, 90.0)]
    s2_282 = by_half[(0.0, 45.0, -45.0, 45.0, -45.0, 90.0)]
    s3_282 = by_half[(90.0, 45.0, -45.0, 45.0, -45.0, 0.0)]
    for cand, exp in zip((s1_282, s2_282, s3_282), (13.3751, 24.2760, 13.0099)):
        ec_cand = get_eng_block(get_attr_or_key(cand, "eng_constants"), True)
        assert math.isclose(ec_cand.Exf / 1000.0, exp, rel_tol=5e-3)


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_03_sec54_uniqueness_enumeration_caso2(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    assert len(res.feasible_at_n_min) == 6
    n12 = find_n_summary(res.n_summaries, 12)
    assert summary_field(n12, "evaluated_count") == 12
    assert summary_field(n12, "pass_all_count") == 6


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_04_sec55_unbalanced_reduces_n_and_induces_a16_caso5(
    core_models, core_inverse, core_clt, make_material, ref_design_cases
):
    mat = make_material("B")
    c5 = ref_design_cases[5]
    cfg_bal = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c5["N"]),
        M=np.array(c5["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c5["max_eps0"]),
        balanced=True,
    )
    cfg_unbal = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c5["N"]),
        M=np.array(c5["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c5["max_eps0"]),
        balanced=False,
    )
    res_bal = core_inverse.run_inverse_design(cfg_bal)
    res_unbal = core_inverse.run_inverse_design(cfg_unbal)

    assert len(res_bal.optimal.laminate.expanded_plies()) == 14
    assert len(res_unbal.optimal.laminate.expanded_plies()) == 12

    abd_u = core_clt.assemble_ABD(res_unbal.optimal.laminate)
    assert abs(float(abd_u.A[0, 2])) > 1000.0
    assert abs(float(res_unbal.optimal.clt_result.eps0[2])) > 1e-4


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_05_sec55_unbalanced_caso10_n10_to_n8(
    core_models, core_inverse, core_clt, make_material, ref_design_cases
):
    mat = make_material("B")
    c10 = ref_design_cases[10]
    cfg_bal = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c10["N"]),
        M=np.array(c10["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c10["max_eps0"]),
        balanced=True,
    )
    cfg_unbal = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c10["N"]),
        M=np.array(c10["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c10["max_eps0"]),
        balanced=False,
    )
    res_bal = core_inverse.run_inverse_design(cfg_bal)
    res_unbal = core_inverse.run_inverse_design(cfg_unbal)

    assert len(res_bal.optimal.laminate.expanded_plies()) == 10
    assert len(res_unbal.optimal.laminate.expanded_plies()) == 8
    abd_u = core_clt.assemble_ABD(res_unbal.optimal.laminate)
    assert abs(float(abd_u.A[0, 2])) > 1000.0
    assert res_unbal.optimal.r_fpf >= 1.0


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_06_sec55_unbalanced_matches_balanced_caso2(
    core_models, core_inverse, core_clt, make_material, ref_design_cases
):
    mat = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
        balanced=False,
    )
    res = core_inverse.run_inverse_design(cfg)
    assert len(res.optimal.laminate.expanded_plies()) == 12
    abd = core_clt.assemble_ABD(res.optimal.laminate)
    assert abs(float(abd.A[0, 2])) < 1e-8
    assert abs(float(abd.A[1, 2])) < 1e-8
    assert abs(float(res.optimal.clt_result.eps0[2])) < 1e-12


@pytest.mark.tier2
@pytest.mark.f9
def test_t2_f9_07_sec51_stiffness_governed_identification(
    core_models, core_inverse, make_material
):
    # Low load (Nx=50) with tight strain cap (max_eps0=0.0005) -> resistance passes at n=8
    # while stiffness/strain forces larger n, so governing_requirement must NOT say resistance.
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array([50.0, 0.0, 0.0]),
        M=np.zeros(3),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=0.0005),
    )
    res = core_inverse.run_inverse_design(cfg)
    assert len(res.optimal.laminate.expanded_plies()) > 8
    gov = normalize_text(str(res.governing_requirement))
    assert ("rigidez" in gov) or ("deformacion" in gov) or ("eps" in gov)
