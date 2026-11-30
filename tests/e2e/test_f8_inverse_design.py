"""Feature F8 E2E Tests: Inverse Laminate Design (§2.3), Paso 5 & 10 Fields (§2.4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    count_mandatory_10_fields,
    find_n_summary,
    get_attr_or_key,
    get_candidate_critical_plies,
    get_candidate_pf_steps,
    get_eng_block,
    get_kappa_m,
    list_summary_ns,
    normalize_text,
    summary_field,
    unwrap_s1_s2_s3,
)
from tests.e2e.conftest import max_consecutive_plies


def _family_counts(angles: list[float]) -> tuple[int, int, int, int]:
    """Return (n_0, n_p45, n_m45, n_90) counts for angles in full expanded laminate."""
    n0 = sum(1 for a in angles if abs(a) < 1e-6 or abs(abs(a) - 180.0) < 1e-6)
    np45 = sum(1 for a in angles if abs(a - 45.0) < 1e-6)
    nm45 = sum(1 for a in angles if abs(a + 45.0) < 1e-6)
    n90 = sum(1 for a in angles if abs(abs(a) - 90.0) < 1e-6)
    return n0, np45, nm45, n90


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (10 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_01_even_n_min_8_search_floor(core_models, core_inverse, make_material):
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array([50.0, 0.0, 0.0]),
        M=np.zeros(3),
        requirements=core_models.DesignRequirements(r_min=1.0),
        n_min=8,
    )
    res = core_inverse.run_inverse_design(cfg)
    assert res.optimal is not None
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    assert len(angles) == 8
    assert len(angles) % 2 == 0
    assert res.optimal.laminate.with_middle_layer is False
    assert all(abs(a - b) < 1e-6 for a, b in zip(angles, reversed(angles)))


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_02_symmetric_balanced_pm45_pair_rule(core_models, core_inverse, make_material):
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array([300.0, 0.0, 0.0]),
        M=np.zeros(3),
        requirements=core_models.DesignRequirements(r_min=1.0),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    n0, np45, nm45, n90 = _family_counts(angles)
    assert np45 == nm45
    assert (np45 + nm45) % 4 == 0
    assert n0 % 2 == 0 and n90 % 2 == 0


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_03_ten_percent_family_rule_at_n12_and_n20(
    core_models, core_inverse, make_material
):
    mat = make_material("A")
    for n_floor in (12, 20):
        cfg = core_inverse.InverseDesignConfig(
            material=mat,
            N=np.array([200.0, 0.0, 0.0]),
            M=np.zeros(3),
            requirements=core_models.DesignRequirements(r_min=1.0),
            n_min=n_floor,
        )
        res = core_inverse.run_inverse_design(cfg)
        angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
        n = len(angles)
        n0, np45, nm45, n90 = _family_counts(angles)
        assert n0 >= 0.10 * n
        assert (np45 + nm45) >= 0.10 * n
        assert n90 >= 0.10 * n


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_04_n22_ten_percent_ceiling_excludes_count_2(
    core_models, core_inverse, make_material
):
    # At n=22, 0.10*22=2.2 -> ceil=3 -> even count >= 4!
    # Under Material A, Nx=1700 kN/m: (16,4,2) has R=1.0404>=1 but violates 10% (2/22=9.09%),
    # while (14,4,4) has R=0.9413<1. Search MUST advance to n=24 (16,4,4) with R~1.0639.
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array([1700.0, 0.0, 0.0]),
        M=np.zeros(3),
        requirements=core_models.DesignRequirements(r_min=1.0),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    n0, np45, nm45, n90 = _family_counts(angles)
    assert len(angles) == 24
    assert (n0, np45 + nm45, n90) == (16, 4, 4)
    assert math.isclose(res.optimal.r_fpf, 1.0639, rel_tol=5e-3)


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_05_n22_valid_feasible_selection_nx1600(
    core_models, core_inverse, make_material
):
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array([1600.0, 0.0, 0.0]),
        M=np.zeros(3),
        requirements=core_models.DesignRequirements(r_min=1.0),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    n0, np45, nm45, n90 = _family_counts(angles)
    assert len(angles) == 22
    assert (n0, np45 + nm45, n90) == (14, 4, 4)
    assert res.optimal.r_fpf >= 1.0


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_06_s1_s2_s3_sequence_construction_n12_444(
    core_models, core_inverse, make_material, ref_design_cases
):
    # Verify S1, S2, S3 ordering for Caso 2 (contains (4,4,4) and (2,8,2) in s1_s2_s3_comparison)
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
    assert len(comp) == 3

    # Also verify feasible_at_n_min contains S1, S2, S3 for (4,4,4) with exact half-laminates
    half_seqs = {
        tuple(p.angle for p in cand.laminate.expanded_plies()[:6])
        for cand in res.feasible_at_n_min
    }
    assert (45.0, -45.0, 0.0, 0.0, 90.0, 90.0) in half_seqs  # S1 (4,4,4)
    assert (0.0, 0.0, 45.0, -45.0, 90.0, 90.0) in half_seqs  # S2 (4,4,4)
    assert (90.0, 90.0, 45.0, -45.0, 0.0, 0.0) in half_seqs  # S3 (4,4,4)


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_07_midplane_crossing_consecutive_counter(make_material, make_laminate):
    mat = make_material("A")
    lam_ok = make_laminate("Ok4", "[90/±45/0_2]s", mat)
    assert max_consecutive_plies([p.angle for p in lam_ok.expanded_plies()]) == 4

    lam_mid_viol = make_laminate("Mid6", "[90/±45/0_3]s", mat)
    assert max_consecutive_plies([p.angle for p in lam_mid_viol.expanded_plies()]) == 6

    lam_outer_viol = make_laminate("Out5", "[0_5/±45/90]s", mat)
    assert max_consecutive_plies([p.angle for p in lam_outer_viol.expanded_plies()]) == 5


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_08_paso5_preserves_counts_and_symmetry_caso1(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("A")
    c1 = ref_design_cases[1]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c1["N"]),
        M=np.array(c1["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c1["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    n0, np45, nm45, n90 = _family_counts(angles)
    assert len(angles) == 16
    assert (n0, np45 + nm45, n90) == (10, 4, 2)
    assert np45 == nm45 == 2
    assert all(abs(a - b) < 1e-6 for a, b in zip(angles, reversed(angles)))
    assert max_consecutive_plies(angles) <= 4
    assert res.optimal.r_fpf >= 1.0
    assert float(np.max(np.abs(res.optimal.clt_result.eps0))) <= c1["max_eps0"] + 1e-12


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_09_infeasible_n_max_clean_handling(core_models, core_inverse, make_material):
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array([800.0, 0.0, 0.0]),
        M=np.zeros(3),
        requirements=core_models.DesignRequirements(r_min=1.0, min_exf_gpa=200.0),
        n_max=10,
    )
    res = core_inverse.run_inverse_design(cfg)
    assert res.optimal is None
    msg = normalize_text(
        str(getattr(res, "message", "")) + " " + str(getattr(res, "governing_requirement", ""))
    )
    assert len(msg) > 0


@pytest.mark.tier1
@pytest.mark.f8
def test_t1_f8_10_mandatory_10_fields_presence_and_types(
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
    assert count_mandatory_10_fields(res.mandatory_10_fields) == 10


# =============================================================================
# Tier 2 — Behavioral & Paso 5 Edge Cases (8 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_01_systematic_search_increments_n8_10_12(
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
    ns = list_summary_ns(res.n_summaries)
    assert ns == [8, 10, 12]
    assert summary_field(find_n_summary(res.n_summaries, 8), "evaluated_count") == 3
    assert summary_field(find_n_summary(res.n_summaries, 10), "evaluated_count") == 6
    assert summary_field(find_n_summary(res.n_summaries, 12), "evaluated_count") == 12
    assert len(res.optimal.laminate.expanded_plies()) == 12


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_02_paso5_triggered_in_caso1_redistribution_log(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("A")
    c1 = ref_design_cases[1]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c1["N"]),
        M=np.array(c1["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c1["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    assert len(res.redistribution_log) >= 1
    assert max_consecutive_plies([p.angle for p in res.optimal.laminate.expanded_plies()]) <= 4


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_03_paso5_triggered_in_caso7_midplane_90_6(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("B")
    c7 = ref_design_cases[7]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c7["N"]),
        M=np.array(c7["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_kappa_m=c7["max_kappa_m"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    assert len(angles) == 12
    assert max_consecutive_plies(angles) <= 4
    assert res.optimal.r_fpf >= 1.0
    assert float(np.max(np.abs(get_kappa_m(res.optimal.clt_result)))) <= c7["max_kappa_m"] + 1e-9


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_04_paso5_intra_n_fallback_to_successive_candidate(
    core_models, core_inverse, make_material
):
    # Material A, Mx=360, My=216: at n=16, #1 S2 (2,4,10) (consec=10) fails R>=1 across ALL
    # <=4 redistributions (max R=0.8908<1). Solver MUST fall back to another n=16 candidate!
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.zeros(3),
        M=np.array([360.0, 216.0, 0.0]),
        requirements=core_models.DesignRequirements(r_min=1.0),
    )
    res = core_inverse.run_inverse_design(cfg)
    assert res.optimal is not None
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    assert len(angles) == 16, "Must succeed within n=16 via intra-n fallback, not jump to n=18"
    assert max_consecutive_plies(angles) <= 4
    assert res.optimal.r_fpf >= 1.0


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_05_paso5_exhaustion_escalates_to_n_plus_2(
    core_models, core_inverse, make_material
):
    # Material A, Mx=360, My=216: across ALL 1,610 consec<=4 (and unconstrained) n=16
    # symmetric balanced layups obeying >=10%, global min max|kappa| with R>=1 is 3.20035 m^-1.
    # Setting max_kappa_m=2.50 exhausts n=16 completely and forces escalation to n=18,
    # where S2 (2,12,4) [0/(±45)_3/90_2]s achieves max|kappa|=2.3113 m^-1 <= 2.50,
    # R_FPF=1.4033 >= 1.0, and max_consec=4 <= 4.
    mat = make_material("A")
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.zeros(3),
        M=np.array([360.0, 216.0, 0.0]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_kappa_m=2.50),
    )
    res = core_inverse.run_inverse_design(cfg)
    assert res.optimal is not None
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    assert len(angles) == 18
    assert max_consecutive_plies(angles) <= 4
    assert res.optimal.r_fpf >= 1.0
    assert float(np.max(np.abs(get_kappa_m(res.optimal.clt_result)))) <= 2.50 + 1e-9


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_06_bending_stiffness_constraint_exf_caso6(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("A")
    c6 = ref_design_cases[6]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c6["N"]),
        M=np.array(c6["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, min_exf_gpa=c6["min_exf_gpa"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    assert len(angles) == 10
    wp = get_eng_block(res.optimal.eng_constants, with_poisson=True)
    assert wp.Exf / 1000.0 >= c6["min_exf_gpa"]
    assert math.isclose(wp.Exf / 1000.0, 114.58, rel_tol=1e-2)
    assert math.isclose(res.optimal.r_fpf, 1.9721, rel_tol=1e-2)


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_07_combined_membrane_bending_curvature_caso9(
    core_models, core_inverse, make_material, ref_design_cases
):
    mat = make_material("A")
    c9 = ref_design_cases[9]
    cfg = core_inverse.InverseDesignConfig(
        material=mat,
        N=np.array(c9["N"]),
        M=np.array(c9["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_kappa_m=c9["max_kappa_m"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
    assert len(angles) == 14
    assert math.isclose(res.optimal.r_fpf, 2.9132, rel_tol=1e-2)
    assert float(np.max(np.abs(get_kappa_m(res.optimal.clt_result)))) <= c9["max_kappa_m"] + 1e-9


@pytest.mark.tier2
@pytest.mark.f8
def test_t2_f8_08_mandatory_10_fields_numerical_accuracy_caso2(
    core_models, core_inverse, make_material, ref_design_cases, ref_caso2_benchmark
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
    opt = res.optimal
    wp = get_eng_block(get_attr_or_key(opt, "eng_constants"), with_poisson=True)
    angles = [p.angle for p in opt.laminate.expanded_plies()]
    n0, np45, nm45, n90 = _family_counts(angles)

    assert len(angles) == 12
    assert math.isclose(sum(p.thickness for p in opt.laminate.expanded_plies()), 3.0, rel_tol=1e-12)
    assert math.isclose(opt.r_fpf, ref_caso2_benchmark["r_fpf"], rel_tol=1e-4)
    assert len(get_candidate_critical_plies(opt)) == 12
    assert math.isclose(opt.r_lpf, ref_caso2_benchmark["r_lpf"], rel_tol=1e-3)
    assert len(get_candidate_pf_steps(opt)) == 2

    counts = (n0, np45 + nm45, n90)
    if counts == (2, 8, 2):
        assert math.isclose(wp.Ex, ref_caso2_benchmark["Ex_mpa"], rel_tol=1e-4)
        assert math.isclose(wp.Gxy, ref_caso2_benchmark["Gxy_mpa"], rel_tol=1e-4)
    elif counts == (4, 4, 4):
        assert math.isclose(wp.Ex, 21842.5, rel_tol=1e-4)
        assert math.isclose(wp.Gxy, 6440.6, rel_tol=1e-4)
    else:
        pytest.fail(f"Unexpected Caso 2 optimal family counts {counts}; expected (2, 8, 2) or (4, 4, 4)")

    s1_282 = [
        c
        for c in res.feasible_at_n_min
        if tuple(p.angle for p in c.laminate.expanded_plies()[:6]) == (45.0, -45.0, 45.0, -45.0, 0.0, 90.0)
    ]
    assert len(s1_282) == 1, "Expected Caso 2 S1 (2,8,2) [(±45)_2/0/90]s in feasible_at_n_min"
    c2 = s1_282[0]
    wp_c2 = get_eng_block(get_attr_or_key(c2, "eng_constants"), with_poisson=True)
    assert math.isclose(wp_c2.Ex, ref_caso2_benchmark["Ex_mpa"], rel_tol=1e-4)
    assert math.isclose(wp_c2.Gxy, ref_caso2_benchmark["Gxy_mpa"], rel_tol=1e-4)
    assert math.isclose(wp_c2.Exf, ref_caso2_benchmark["Exf_mpa"], rel_tol=1e-4)
    assert math.isclose(wp_c2.Eyf, ref_caso2_benchmark["Eyf_mpa"], rel_tol=1e-4)
    assert math.isclose(wp_c2.Gxyf, ref_caso2_benchmark["Gxyf_mpa"], rel_tol=1e-4)
    assert math.isclose(c2.r_fpf, ref_caso2_benchmark["r_fpf"], rel_tol=1e-4)
    assert math.isclose(c2.r_lpf, ref_caso2_benchmark["r_lpf"], rel_tol=1e-3)
