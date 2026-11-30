"""Tier 4 Real-World End-to-End Reference Workflows & Workspace Preservation."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    all_visible_text,
    collect_widgets,
    count_mandatory_10_fields,
    extract_qi_metrics,
    find_widget,
    get_candidate_critical_plies,
    get_eng_block,
    get_kappa_m,
    normalize_text,
    preload_case,
    unwrap_s1_s2_s3,
)
from tests.e2e.conftest import (
    CASO2_ELAMX,
    CASO_2_ELAMX,
    HERRAMIENTA_DIR,
    V1_ELAMX,
    V2_ELAMX,
    V3_ELAMX,
    VALIDACION_ELAMX_DIR,
    assert_rel_pct,
    max_consecutive_plies,
)


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _family_counts(angles: list[float]) -> tuple[int, int, int, int]:
    n0 = sum(1 for a in angles if abs(a) < 1e-6 or abs(abs(a) - 180.0) < 1e-6)
    np45 = sum(1 for a in angles if abs(a - 45.0) < 1e-6)
    nm45 = sum(1 for a in angles if abs(a + 45.0) < 1e-6)
    n90 = sum(1 for a in angles if abs(abs(a) - 90.0) < 1e-6)
    return n0, np45, nm45, n90


@pytest.mark.tier4
@pytest.mark.f1
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.f9
def test_t4_e2e_01_tabla2_v1_v2_v3_against_elamx_json(
    make_material, make_laminate, core_clt, core_failure, ref_validation_cases, elamx_comparacion_data
):
    for key in ("V1", "V2", "V3"):
        ref = ref_validation_cases[key]
        mat = make_material(ref["material"])
        lam = make_laminate(key, ref["layup"], mat)
        abd = core_clt.assemble_ABD(lam)
        clt_res = core_clt.solve_clt(lam, np.array(ref["N"]), np.array(ref["M"]))
        ec = core_clt.compute_engineering_constants(abd)
        wp = get_eng_block(ec, True)
        km = get_kappa_m(clt_res)

        actual_map = {
            "εx⁰": float(clt_res.eps0[0]),
            "εy⁰": float(clt_res.eps0[1]),
            "γxy⁰": float(clt_res.eps0[2]),
            "κx [1/m]": float(km[0]),
            "κy [1/m]": float(km[1]),
            "κxy [1/m]": float(km[2]),
        }
        if key == "V3":
            fail_res = core_failure.evaluate_laminate_failure(clt_res, lam)
            actual_map["R (Tsai-Wu)"] = float(fail_res.r_fpf)
            pf = core_failure.run_progressive_failure(lam, np.array(ref["N"]), np.array(ref["M"]), d=1e-3)
            assert_rel_pct(pf.r_fpf, ref["r_fpf"], 0.01, "V3 R_FPF")
            assert_rel_pct(pf.steps[1].load_factor, ref["r_step2"], 0.05, "V3 step2")
            assert_rel_pct(pf.r_lpf, ref["r_lpf"], 0.05, "V3 R_LPF")

        for row in elamx_comparacion_data[key]["filas"]:
            mag = row["magnitud"]
            if row["dif_pct"] is None:
                assert abs(actual_map[mag]) < 1e-10
            else:
                assert_rel_pct(actual_map[mag], float(row["elamx"]), 0.01, f"{key} {mag}")

        assert_rel_pct(wp.Ex, ref["Ex_mpa"], 0.01, f"{key} Ex")
        assert_rel_pct(wp.Ey, ref["Ey_mpa"], 0.01, f"{key} Ey")
        assert_rel_pct(wp.Exf, ref["Exf_mpa"], 0.01, f"{key} Exf")
        assert_rel_pct(wp.Eyf, ref["Eyf_mpa"], 0.01, f"{key} Eyf")


@pytest.mark.tier4
@pytest.mark.f5
@pytest.mark.f7
@pytest.mark.f8
@pytest.mark.f9
def test_t4_e2e_02_caso2_full_pipeline_inverse_tie_lpf_sec5(
    core_models, core_inverse, make_material, ref_design_cases, ref_caso2_benchmark
):
    mat_b = make_material("B")
    c2 = ref_design_cases[2]
    cfg = core_inverse.InverseDesignConfig(
        material=mat_b,
        N=np.array(c2["N"]),
        M=np.array(c2["M"]),
        requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
    )
    res = core_inverse.run_inverse_design(cfg)
    opt = res.optimal
    assert len(opt.laminate.expanded_plies()) == 12
    assert_rel_pct(opt.r_fpf, ref_caso2_benchmark["r_fpf"], 0.01, "Caso2 R_FPF")
    assert len(get_candidate_critical_plies(opt)) == 12
    assert_rel_pct(opt.r_lpf, ref_caso2_benchmark["r_lpf"], 0.05, "Caso2 R_LPF")
    assert count_mandatory_10_fields(res.mandatory_10_fields) == 10
    qi = extract_qi_metrics(res.quasi_isotropic_comparison)
    assert qi["n_qi"] == 16
    assert math.isclose(qi["saved_pct"], 25.0, rel_tol=1e-6)
    assert len(res.feasible_at_n_min) == 6
    assert len(unwrap_s1_s2_s3(res.s1_s2_s3_comparison)) == 3

    unbal = core_inverse.run_inverse_design(
        core_inverse.InverseDesignConfig(
            material=mat_b,
            N=np.array(c2["N"]),
            M=np.array(c2["M"]),
            requirements=core_models.DesignRequirements(r_min=1.0, max_eps0=c2["max_eps0"]),
            balanced=False,
        )
    )
    assert len(unbal.optimal.laminate.expanded_plies()) == 12


@pytest.mark.tier4
@pytest.mark.f1
@pytest.mark.f7
@pytest.mark.f8
def test_t4_e2e_03_all_11_casos_tabla4_end_to_end(
    core_models, core_presets, core_inverse, make_material, ref_design_cases, ref_tabla4_n_min
):
    for case_id in range(1, 12):
        spec = ref_design_cases[case_id]
        mat = make_material(spec["mat"])
        reqs = core_models.DesignRequirements(
            r_min=1.0,
            max_eps0=spec["max_eps0"],
            max_kappa_m=spec["max_kappa_m"],
            min_exf_gpa=spec["min_exf_gpa"],
        )
        cfg = core_inverse.InverseDesignConfig(
            material=mat,
            N=np.array(spec["N"]),
            M=np.array(spec["M"]),
            requirements=reqs,
        )
        res = core_inverse.run_inverse_design(cfg)
        assert res.optimal is not None, f"Caso {case_id} returned no optimal solution"
        angles = [p.angle for p in res.optimal.laminate.expanded_plies()]
        n = len(angles)
        assert n == ref_tabla4_n_min[case_id], f"Caso {case_id}: expected n={ref_tabla4_n_min[case_id]}, got {n}"
        assert n >= 8 and n % 2 == 0
        n0, np45, nm45, n90 = _family_counts(angles)
        assert np45 == nm45
        assert n0 >= 0.10 * n and (np45 + nm45) >= 0.10 * n and n90 >= 0.10 * n
        assert all(abs(a - b) < 1e-6 for a, b in zip(angles, reversed(angles)))
        assert max_consecutive_plies(angles) <= 4
        assert res.optimal.r_fpf >= 1.0
        if spec["max_eps0"] is not None:
            assert float(np.max(np.abs(res.optimal.clt_result.eps0))) <= spec["max_eps0"] + 1e-10
        if spec["max_kappa_m"] is not None:
            assert float(np.max(np.abs(get_kappa_m(res.optimal.clt_result)))) <= spec["max_kappa_m"] + 1e-9
        if spec["min_exf_gpa"] is not None:
            wp = get_eng_block(res.optimal.eng_constants, True)
            assert wp.Exf / 1000.0 >= spec["min_exf_gpa"] - 1e-9
        assert count_mandatory_10_fields(res.mandatory_10_fields) == 10
        assert res.optimal.r_lpf >= res.optimal.r_fpf


@pytest.mark.tier4
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f7
@pytest.mark.f10
def test_t4_e2e_04_elamx_import_to_clt_and_lpf_caso2_and_v3(
    core_elamx_io, core_clt, core_failure
):
    d_c2 = core_elamx_io.load_elamx(CASO_2_ELAMX)
    idx2 = next(i for i, l in enumerate(d_c2.laminates) if "02" in l.name)
    idx3 = next(i for i, l in enumerate(d_c2.laminates) if "03" in l.name)

    lam2, lc2 = d_c2.laminates[idx2], d_c2.load_cases[idx2]
    clt2 = core_clt.solve_clt(lam2, lc2.N, lc2.M)
    pf2 = core_failure.run_progressive_failure(lam2, lc2.N, lc2.M, d=1e-3)
    assert_rel_pct(float(clt2.eps0[0]), 0.0029388489208633088, 0.01, "Caso_2 Lam2 epsx0")
    assert_rel_pct(pf2.r_fpf, 1.150449, 0.01, "Caso_2 Lam2 R_FPF")
    assert_rel_pct(pf2.r_lpf, 6.0015, 0.05, "Caso_2 Lam2 R_LPF")

    lam3, lc3 = d_c2.laminates[idx3], d_c2.load_cases[idx3]
    clt3 = core_clt.solve_clt(lam3, lc3.N, lc3.M)
    assert_rel_pct(float(clt3.eps0[0]), 0.004165625260351579, 0.01, "Caso_2 Lam3 degraded epsx0")

    d_v3 = core_elamx_io.load_elamx(V3_ELAMX)
    pf_v3 = core_failure.run_progressive_failure(
        d_v3.laminates[0], d_v3.load_cases[0].N, d_v3.load_cases[0].M, d=1e-3
    )
    assert_rel_pct(pf_v3.r_fpf, 1.598408, 0.01, "V3.elamx R_FPF")
    assert_rel_pct(pf_v3.r_lpf, 3.0184, 0.05, "V3.elamx R_LPF")


@pytest.mark.tier4
@pytest.mark.ui
@pytest.mark.f1
def test_t4_e2e_05_spanish_only_ui_and_exclusion_of_extra_elamx_tools(app_runner):
    at = app_runner()
    vis = normalize_text(all_visible_text(at))

    # Required Spanish domain terminology
    for expected in ("material", "laminad"):
        assert expected in vis

    # Prohibited out-of-scope eLamX2 modules
    for forbidden in (
        "buckling",
        "pandeo",
        "frecuencias naturales",
        "vibracion",
        "higrotermic",
        "hygrothermal",
        "puck",
        "larc03",
        "hashin",
        "regla de mezclas",
        "envolvente 3d",
    ):
        assert forbidden not in vis, f"Out-of-scope eLamX2 module '{forbidden}' appeared in UI"

    # Untranslated English headings
    for eng in ("new laminate", "reserve factor", "effective stiffness", "material editor"):
        assert eng not in vis, f"Untranslated English UI string '{eng}' detected"


@pytest.mark.tier4
@pytest.mark.ui
@pytest.mark.f1
@pytest.mark.f4
@pytest.mark.f7
@pytest.mark.f8
@pytest.mark.f9
def test_t4_e2e_06_full_apptest_punto3_punto5_user_journey(app_runner):
    at = app_runner()

    # Step 1: Preload Caso 2 in sidebar (required)
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))
    assert "250" in normalize_text(all_main_text(at)), (
        "Expected Caso 2 load (250) in main workspace after preload"
    )

    # Step 2: Trigger inverse calculation (required)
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
    assert ("6.00" in vis) or ("6,00" in vis)
    assert "25" in vis


@pytest.mark.tier4
@pytest.mark.f2
@pytest.mark.f3
@pytest.mark.f4
@pytest.mark.f6
@pytest.mark.f7
def test_t4_e2e_07_asymmetric_hybrid_and_r4_robustness_journey(
    core_models, make_material, make_laminate, core_clt, core_failure
):
    mat_a = make_material("A")
    mat_b = make_material("B")
    plies = [
        make_laminate("tmpA", "0", mat_a, symmetric=False).plies[0],
        make_laminate("tmpB", "45", mat_b, symmetric=False).plies[0],
    ]
    lam_hyb = core_models.Laminate("HybridAsym", plies=plies, symmetric=False)
    abd = core_clt.assemble_ABD(lam_hyb)
    assert abd.is_asymmetric is True

    N = np.array([150.0, 0.0, 0.0])
    M = np.array([20.0, 0.0, 0.0])
    clt_res = core_clt.solve_clt(lam_hyb, N, M)
    ec = core_clt.compute_engineering_constants(abd)
    assert ec.is_asymmetric is True
    assert np.max(np.abs(get_kappa_m(clt_res))) > 1e-3

    # Sequential R4 edge: zero load -> no crash
    clt_zero = core_clt.solve_clt(lam_hyb, np.zeros(3), np.zeros(3))
    assert math.isinf(core_failure.evaluate_laminate_failure(clt_zero, lam_hyb).r_fpf)


@pytest.mark.tier4
@pytest.mark.f10
def test_t4_e2e_08_herramienta_tarea3_unmodified(core_elamx_io):
    monitored = [
        CASO_2_ELAMX,
        V1_ELAMX,
        V2_ELAMX,
        V3_ELAMX,
        CASO2_ELAMX,
        VALIDACION_ELAMX_DIR / "comparacion_elamx.json",
    ]
    for p in monitored:
        assert p.exists(), f"Missing reference artifact: {p}"

    before = {p: (_sha256(p), p.stat().st_mtime_ns) for p in monitored}
    file_count_before = sum(1 for _ in HERRAMIENTA_DIR.rglob("*"))

    # Perform read-only loads via elamx_io
    for elamx_file in (CASO_2_ELAMX, V1_ELAMX, V2_ELAMX, V3_ELAMX, CASO2_ELAMX):
        core_elamx_io.load_elamx(elamx_file)

    after = {p: (_sha256(p), p.stat().st_mtime_ns) for p in monitored}
    file_count_after = sum(1 for _ in HERRAMIENTA_DIR.rglob("*"))

    assert before == after, "Reference files must remain strictly unmodified"
    assert file_count_before == file_count_after, "No files may be added/removed in Herramienta_Tarea3"
