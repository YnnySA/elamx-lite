"""Feature F6 E2E Tests: Effective Membrane & Flexural Engineering Constants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import all_main_text, get_eng_block, normalize_text, preload_case


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f6
def test_t1_f6_01_eng_constants_v1_with_and_without_poisson(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V1"]
    mat_v = make_material("V")
    lam = make_laminate("V1", ref["layup"], mat_v)
    abd = core_clt.assemble_ABD(lam)
    ec = core_clt.compute_engineering_constants(abd)

    wp = get_eng_block(ec, with_poisson=True)
    assert_rel_pct(wp.Ex, ref["Ex_mpa"], 0.01, "V1 Ex")
    assert_rel_pct(wp.Ey, ref["Ey_mpa"], 0.01, "V1 Ey")
    assert_rel_pct(wp.Gxy, ref["Gxy_mpa"], 0.01, "V1 Gxy")
    assert_rel_pct(wp.nuxy, ref["nuxy"], 0.01, "V1 nuxy")
    assert_rel_pct(wp.Exf, ref["Exf_mpa"], 0.01, "V1 Exf")
    assert_rel_pct(wp.Eyf, ref["Eyf_mpa"], 0.01, "V1 Eyf")
    assert_rel_pct(wp.Gxyf, ref["Gxyf_mpa"], 0.01, "V1 Gxyf")
    assert_rel_pct(wp.nuxyf, ref["nuxyf"], 0.01, "V1 nuxyf")

    if hasattr(ec, "without_poisson"):
        wop = ec.without_poisson
        assert_rel_pct(wop.Ex, ref["Ex_no_poisson_mpa"], 0.01, "V1 Ex no-Poisson")
        assert_rel_pct(wop.Exf, ref["Exf_no_poisson_mpa"], 0.01, "V1 Exf no-Poisson")
        assert_rel_pct(wop.Eyf, ref["Eyf_no_poisson_mpa"], 0.01, "V1 Eyf no-Poisson")


@pytest.mark.tier1
@pytest.mark.f6
def test_t1_f6_02_eng_constants_v2_full_d_coupling(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V2"]
    mat_v = make_material("V")
    lam = make_laminate("V2", ref["layup"], mat_v)
    abd = core_clt.assemble_ABD(lam)
    ec = core_clt.compute_engineering_constants(abd)

    wp = get_eng_block(ec, with_poisson=True)
    assert_rel_pct(wp.Ex, ref["Ex_mpa"], 0.01, "V2 Ex")
    assert_rel_pct(wp.Ey, ref["Ey_mpa"], 0.01, "V2 Ey")
    assert_rel_pct(wp.Gxy, ref["Gxy_mpa"], 0.01, "V2 Gxy")
    assert_rel_pct(wp.Exf, ref["Exf_mpa"], 0.01, "V2 Exf")
    assert_rel_pct(wp.Eyf, ref["Eyf_mpa"], 0.01, "V2 Eyf")
    assert_rel_pct(wp.Gxyf, ref["Gxyf_mpa"], 0.01, "V2 Gxyf")

    if hasattr(ec, "without_poisson"):
        wop = ec.without_poisson
        assert_rel_pct(wop.Ex, ref["Ex_no_poisson_mpa"], 0.01, "V2 Ex no-Poisson")
        assert_rel_pct(wop.Exf, ref["Exf_no_poisson_mpa"], 0.01, "V2 Exf no-Poisson")
        assert_rel_pct(wop.Eyf, ref["Eyf_no_poisson_mpa"], 0.01, "V2 Eyf no-Poisson")
        assert_rel_pct(wop.Gxyf, ref["Gxyf_no_poisson_mpa"], 0.01, "V2 Gxyf no-Poisson")


@pytest.mark.tier1
@pytest.mark.f6
def test_t1_f6_03_eng_constants_v3(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_validation_cases["V3"]
    mat_a = make_material("A")
    lam = make_laminate("V3", ref["layup"], mat_a)
    ec = core_clt.compute_engineering_constants(core_clt.assemble_ABD(lam))
    wp = get_eng_block(ec, with_poisson=True)

    assert_rel_pct(wp.Ex, ref["Ex_mpa"], 0.01, "V3 Ex")
    assert_rel_pct(wp.Ey, ref["Ey_mpa"], 0.01, "V3 Ey")
    assert_rel_pct(wp.Gxy, ref["Gxy_mpa"], 0.01, "V3 Gxy")
    assert_rel_pct(wp.nuxy, ref["nuxy"], 0.01, "V3 nuxy")
    assert_rel_pct(wp.Exf, ref["Exf_mpa"], 0.01, "V3 Exf")
    assert_rel_pct(wp.Eyf, ref["Eyf_mpa"], 0.01, "V3 Eyf")
    assert_rel_pct(wp.Gxyf, ref["Gxyf_mpa"], 0.01, "V3 Gxyf")


@pytest.mark.tier1
@pytest.mark.f6
def test_t1_f6_04_eng_constants_caso2(
    make_material, make_laminate, core_clt, ref_caso2_benchmark
):
    from tests.e2e.conftest import assert_rel_pct

    ref = ref_caso2_benchmark
    mat_b = make_material("B")
    lam = make_laminate("Caso2", ref["layup"], mat_b)
    ec = core_clt.compute_engineering_constants(core_clt.assemble_ABD(lam))
    wp = get_eng_block(ec, with_poisson=True)

    assert_rel_pct(wp.Ex, ref["Ex_mpa"], 0.01, "Caso2 Ex")
    assert_rel_pct(wp.Gxy, ref["Gxy_mpa"], 0.01, "Caso2 Gxy")
    assert_rel_pct(wp.nuxy, ref["nuxy"], 0.01, "Caso2 nuxy")
    assert_rel_pct(wp.Exf, ref["Exf_mpa"], 0.01, "Caso2 Exf")
    assert_rel_pct(wp.Eyf, ref["Eyf_mpa"], 0.01, "Caso2 Eyf")
    assert_rel_pct(wp.Gxyf, ref["Gxyf_mpa"], 0.01, "Caso2 Gxyf")


@pytest.mark.tier1
@pytest.mark.f6
def test_t1_f6_05_eng_constants_reciprocity_identity(
    make_material, make_laminate, core_clt, ref_validation_cases, ref_caso2_benchmark
):
    for name, ref in [
        ("V1", ref_validation_cases["V1"]),
        ("V2", ref_validation_cases["V2"]),
        ("V3", ref_validation_cases["V3"]),
        ("Caso2", ref_caso2_benchmark),
    ]:
        mat = make_material(ref["material"])
        lam = make_laminate(name, ref["layup"], mat)
        ec = core_clt.compute_engineering_constants(core_clt.assemble_ABD(lam))
        wp = get_eng_block(ec, with_poisson=True)
        assert abs(wp.nuxy / wp.Ex - wp.nuyx / wp.Ey) < 1e-10
        assert abs(wp.nuxyf / wp.Exf - wp.nuyxf / wp.Eyf) < 1e-10


# =============================================================================
# Tier 2 — Negative, Boundary & Physical Edge Cases (3 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f6
def test_t2_f6_01_eng_constants_asymmetric_uses_abd_inv_not_a_inv(
    make_material, make_laminate, core_clt
):
    mat_a = make_material("A")
    lam = make_laminate("Asym", "0/90", mat_a, symmetric=False)
    abd = core_clt.assemble_ABD(lam)
    ec = core_clt.compute_engineering_constants(abd)

    assert ec.is_asymmetric is True
    wp = get_eng_block(ec, with_poisson=True)
    # Exact [ABD]^-1[0,0] differs measurably from isolated inv(A)[0,0]
    a_inv_isolated = np.linalg.inv(abd.A)
    ex_isolated = 1.0 / (abd.total_thickness * a_inv_isolated[0, 0])
    ex_exact_abd = 1.0 / (abd.total_thickness * abd.ABD_inv[0, 0])
    assert math.isclose(wp.Ex, ex_exact_abd, rel_tol=1e-9)
    assert abs(wp.Ex - ex_isolated) > 100.0  # coupling is ~tens of GPa!


@pytest.mark.tier2
@pytest.mark.f6
def test_t2_f6_02_eng_constants_full_d_includes_d16_d26(
    make_material, make_laminate, core_clt, ref_validation_cases
):
    ref = ref_validation_cases["V2"]
    mat_v = make_material("V")
    lam = make_laminate("V2", ref["layup"], mat_v)
    abd = core_clt.assemble_ABD(lam)
    ec = core_clt.compute_engineering_constants(abd)
    wp = get_eng_block(ec, with_poisson=True)

    # Naive [D] ignoring D16/D26 would give a wrong Exf
    D_no_16 = abd.D.copy()
    D_no_16[0, 2] = D_no_16[2, 0] = 0.0
    D_no_16[1, 2] = D_no_16[2, 1] = 0.0
    d_inv_naive = np.linalg.inv(D_no_16)
    exf_naive = 12.0 / ((abd.total_thickness ** 3) * d_inv_naive[0, 0])

    assert abs(wp.Exf - exf_naive) > 500.0  # V2 exact diff is 686.26 MPa (~0.58% >> 0.01%)
    assert math.isclose(wp.Exf, ref["Exf_mpa"], rel_tol=1e-4)


@pytest.mark.tier2
@pytest.mark.f6
def test_t2_f6_03_eng_constants_unidirectional_0deg_identity(
    make_material, make_laminate, core_clt
):
    mat_a = make_material("A")
    lam = make_laminate("UD0", "[0/0]s", mat_a)
    ec = core_clt.compute_engineering_constants(core_clt.assemble_ABD(lam))
    wp = get_eng_block(ec, with_poisson=True)

    assert math.isclose(wp.Ex, mat_a.E1, rel_tol=1e-9)
    assert math.isclose(wp.Exf, mat_a.E1, rel_tol=1e-9)
    assert math.isclose(wp.Ey, mat_a.E2, rel_tol=1e-9)
    assert math.isclose(wp.Eyf, mat_a.E2, rel_tol=1e-9)
    assert math.isclose(wp.Gxy, mat_a.G12, rel_tol=1e-9)
    assert math.isclose(wp.Gxyf, mat_a.G12, rel_tol=1e-9)
    assert math.isclose(wp.nuxy, mat_a.nu12, rel_tol=1e-9)
    assert math.isclose(wp.nuxyf, mat_a.nu12, rel_tol=1e-9)


# =============================================================================
# Tier 3 — Streamlit AppTest UI Test (1 test)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f6
def test_t3_ui_08_apptest_engineering_constants_v2_tables(app_runner):
    at = app_runner()

    preload_case(at, "v2", select_tokens=("validacion", "caso", "tabla 2"))

    vis = normalize_text(all_main_text(at))
    assert "constantes" in vis or "ingenieria" in vis
    assert "poisson" in vis
    assert any(
        tok in vis for tok in ("64.85", "64,85", "64854", "117.8", "117,8", "117799")
    ), f"Expected V2 effective moduli (Ex~64.85 / Exf~117.8 GPa) in main UI, got: {vis[:400]}"
