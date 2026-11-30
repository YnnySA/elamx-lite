"""Feature F3 E2E Tests: Laminate Editor, Layup Parser, Symmetry & Thickness."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    collect_widgets,
    find_widget,
    normalize_text,
    parse_layup,
)


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (7 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_01_parse_layup_standard_notations(core_models, make_material):
    mat = make_material("A")
    crit = core_models.FailureCriterion.TSAI_WU

    p1, s1 = parse_layup(core_models, "[0/90]s", mat, 0.15, crit)
    assert s1 is True and [p.angle for p in p1] == [0.0, 90.0]

    p2, s2 = parse_layup(core_models, "[0/+45/-45]s", mat, 0.15, crit)
    assert s2 is True and [p.angle for p in p2] == [0.0, 45.0, -45.0]

    p3, s3 = parse_layup(core_models, "[0/±45/90]s", mat, 0.15, crit)
    assert s3 is True and [p.angle for p in p3] == [0.0, 45.0, -45.0, 90.0]

    p4, s4 = parse_layup(core_models, "0/45/-45/90", mat, 0.15, crit)
    assert s4 is False and [p.angle for p in p4] == [0.0, 45.0, -45.0, 90.0]


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_02_parse_layup_repeated_groups_caso2(core_models, make_material):
    mat = make_material("B")
    crit = core_models.FailureCriterion.TSAI_WU
    for expr in ("[(±45)_2/0/90]s", "[(±45)2/0/90]s"):
        plies, sym = parse_layup(core_models, expr, mat, 0.25, crit)
        assert sym is True
        assert [p.angle for p in plies] == [45.0, -45.0, 45.0, -45.0, 0.0, 90.0]
        lam = core_models.Laminate(name="Caso2", plies=plies, symmetric=sym)
        assert len(lam.expanded_plies()) == 12


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_03_expanded_plies_symmetric_even(core_models, make_material):
    mat = make_material("A")
    plies = [core_models.Ply(angle=a, thickness=0.15, material=mat) for a in (0, 45, -45, 90)]
    lam = core_models.Laminate(name="S", plies=plies, symmetric=True, with_middle_layer=False)
    assert [p.angle for p in lam.expanded_plies()] == [0, 45, -45, 90, 90, -45, 45, 0]


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_04_expanded_plies_symmetric_with_middle_layer(core_models, make_material):
    mat = make_material("A")
    plies = [core_models.Ply(angle=a, thickness=0.15, material=mat) for a in (0, 45, 90)]
    lam = core_models.Laminate(name="Mid", plies=plies, symmetric=True, with_middle_layer=True)
    assert [p.angle for p in lam.expanded_plies()] == [0, 45, 90, 45, 0]


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_05_expanded_plies_asymmetric(core_models, make_material):
    mat = make_material("A")
    plies = [core_models.Ply(angle=a, thickness=0.15, material=mat) for a in (0, 45, 90)]
    lam = core_models.Laminate(name="Asym", plies=plies, symmetric=False)
    assert [p.angle for p in lam.expanded_plies()] == [0, 45, 90]


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_06_expanded_plies_invert_z(core_models, make_material):
    mat = make_material("A")
    plies = [core_models.Ply(angle=a, thickness=0.15, material=mat) for a in (0, 45, 90)]
    lam = core_models.Laminate(name="Inv", plies=plies, symmetric=False, invert_z=True)
    assert [p.angle for p in lam.expanded_plies()] == [90, 45, 0]


@pytest.mark.tier1
@pytest.mark.f3
def test_t1_f3_07_compact_notation_and_thickness_summary(
    core_models, make_material, make_laminate, ref_validation_cases, ref_caso2_benchmark
):
    specs = [
        ("V1", ref_validation_cases["V1"]),
        ("V2", ref_validation_cases["V2"]),
        ("V3", ref_validation_cases["V3"]),
        ("Caso2", ref_caso2_benchmark),
    ]
    for name, ref in specs:
        mat = make_material(ref["material"])
        lam = make_laminate(name, ref["layup"], mat)
        expanded = lam.expanded_plies()
        assert len(expanded) == ref["n"]
        assert math.isclose(sum(p.thickness for p in expanded), ref["h"], rel_tol=1e-12)
        compact = lam.compact_notation()
        assert isinstance(compact, str) and compact.endswith(("s", "S"))
        # Round-trip compact notation back through parse_layup_string
        rt_plies, rt_sym = parse_layup(
            core_models, compact, mat, mat.default_thickness, core_models.FailureCriterion.TSAI_WU
        )
        rt_lam = core_models.Laminate(name=f"{name}_rt", plies=rt_plies, symmetric=rt_sym)
        assert [p.angle for p in rt_lam.expanded_plies()] == [p.angle for p in expanded]


# =============================================================================
# Tier 2 — Negative, Boundary & Physical Edge Cases (7 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f3
@pytest.mark.parametrize("bad_expr", ["", "   ", "[]", "[0/abc]s", "[0/45", "[0//90]s"])
def test_t2_f3_01_parse_layup_rejects_empty_and_malformed(core_models, make_material, bad_expr):
    mat = make_material("A")
    with pytest.raises(ValueError):
        parse_layup(core_models, bad_expr, mat, 0.15, core_models.FailureCriterion.TSAI_WU)


@pytest.mark.tier2
@pytest.mark.f3
def test_t2_f3_02_laminate_empty_plies_rejected(core_models, core_clt):
    with pytest.raises(ValueError):
        lam = core_models.Laminate(name="Empty", plies=[], symmetric=False)
        core_clt.assemble_ABD(lam)


@pytest.mark.tier2
@pytest.mark.f3
@pytest.mark.parametrize("bad_t", [0.0, -0.1])
def test_t2_f3_03_ply_rejects_non_positive_thickness(core_models, make_material, bad_t):
    mat = make_material("A")
    with pytest.raises(ValueError):
        core_models.Ply(angle=0.0, thickness=bad_t, material=mat)


@pytest.mark.tier2
@pytest.mark.f3
def test_t2_f3_04_ply_angle_periodicity_equivalence(make_material, make_laminate, core_clt):
    mat = make_material("A")
    lam1 = make_laminate("L1", "360/-45", mat, symmetric=False)
    lam2 = make_laminate("L2", "0/315", mat, symmetric=False)
    lam3 = make_laminate("L3", "180/135", mat, symmetric=False)
    abd1 = core_clt.assemble_ABD(lam1)
    abd2 = core_clt.assemble_ABD(lam2)
    abd3 = core_clt.assemble_ABD(lam3)
    assert np.allclose(abd1.ABD, abd2.ABD, atol=1e-9, rtol=1e-11)
    assert np.allclose(abd1.ABD, abd3.ABD, atol=1e-9, rtol=1e-11)


@pytest.mark.tier2
@pytest.mark.f3
def test_t2_f3_05_symmetric_single_ply_with_middle_layer(core_models, make_material):
    mat = make_material("A")
    ply = [core_models.Ply(angle=0.0, thickness=0.15, material=mat)]
    lam_mid = core_models.Laminate("OneMid", plies=ply, symmetric=True, with_middle_layer=True)
    lam_dup = core_models.Laminate("OneDup", plies=ply, symmetric=True, with_middle_layer=False)
    assert len(lam_mid.expanded_plies()) == 1
    assert len(lam_dup.expanded_plies()) == 2


@pytest.mark.tier2
@pytest.mark.f3
def test_t2_f3_06_laminate_offset_induces_coupling_B(core_models, make_material, core_clt):
    mat = make_material("A")
    plies = [core_models.Ply(angle=0.0, thickness=0.15, material=mat)]
    lam = core_models.Laminate("Offset", plies=plies, symmetric=True, offset=0.5)
    abd = core_clt.assemble_ABD(lam)
    assert abd.is_asymmetric is True
    assert np.allclose(abd.z_mid, np.array([0.575, 0.425]), atol=1e-12)
    assert math.isclose(abd.B[0, 0], 0.5 * abd.A[0, 0], rel_tol=1e-12)


@pytest.mark.tier2
@pytest.mark.f3
def test_t2_f3_07_hybrid_multimaterial_nonuniform_thickness(core_models, make_material, core_clt):
    mat_a = make_material("A")
    mat_b = make_material("B")
    plies = [
        core_models.Ply(angle=0.0, thickness=0.15, material=mat_a),
        core_models.Ply(angle=90.0, thickness=0.25, material=mat_b),
    ]
    lam = core_models.Laminate("Hybrid", plies=plies, symmetric=True)
    abd = core_clt.assemble_ABD(lam)
    assert math.isclose(abd.total_thickness, 0.80, rel_tol=1e-12)
    assert abd.is_asymmetric is False
    assert np.max(np.abs(abd.B)) < 1e-10
    Q0 = core_clt.compute_Qbar(core_clt.compute_Q(mat_a), 0.0)
    Q90 = core_clt.compute_Qbar(core_clt.compute_Q(mat_b), 90.0)
    expected_A = 2.0 * (0.15 * Q0 + 0.25 * Q90)
    assert np.allclose(abd.A, expected_A, rtol=1e-12, atol=1e-9)


# =============================================================================
# Tier 3 — Streamlit AppTest UI Test (1 test)
# =============================================================================


@pytest.mark.tier3
@pytest.mark.ui
@pytest.mark.f3
def test_t3_ui_04_apptest_laminate_editor_notation_and_symmetry(app_runner):
    at = app_runner()

    all_texts = collect_widgets(at, "text_input", "text_area")
    seq_input = find_widget(all_texts, "secuencia", "apilamiento", "notacion", "layup", required=True)
    seq_input.input("[0/±45/90]s").run()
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

    seq_input = find_widget(
        collect_widgets(at, "text_input", "text_area"),
        "secuencia",
        "apilamiento",
        "notacion",
        "layup",
        required=True,
    )
    seq_input.input("[0/±30/90]s").run()
    assert not at.exception

    apply_btn2 = find_widget(
        collect_widgets(at, "button"),
        "aplicar secuencia",
        "aplicar",
        "interpretar",
        "generar",
        required=False,
    )
    if apply_btn2 is not None:
        apply_btn2.click().run()
        assert not at.exception

    text_norm = normalize_text(all_main_text(at))
    assert "30" in text_norm and "8" in text_norm, (
        f"Expected re-parsed [0/±30/90]s (angle 30, 8 plies) in main area, got: {text_norm[:400]}"
    )
