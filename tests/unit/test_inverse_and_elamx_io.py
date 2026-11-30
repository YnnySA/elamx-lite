"""Pruebas unitarias para el módulo inverso (§2.3, §2.4, §5) y lectura/escritura .elamx."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import core
import core.inverse as inv_mod
from core.clt import compute_engineering_constants, solve_clt
from core.elamx_io import ElamxProjectData, export_elamx, load_elamx
from core.failure import evaluate_laminate_failure, run_progressive_failure
from core.inverse import (
    DesignRequirements,
    GoverningRequirementInfo,
    InverseDesignConfig,
    InverseDesignResult,
    Mandatory10Fields,
    NSearchSummary,
    QuasiIsotropicComparison,
    SequenceComparisonEntry,
    UnbalancedComparison,
    compare_balanced_vs_unbalanced,
    generate_family_counts,
    max_consecutive_plies,
    min_plies_per_family,
    run_inverse_design,
)
from core.models import FailureCriterion, Laminate, LoadCase, Material, Ply
from core.presets import (
    get_design_case,
    get_material_preset,
    get_validation_case,
)


_TAREA3_ROOT = Path(__file__).resolve().parents[3]
_CASO2_ELAMX = _TAREA3_ROOT / "Caso_2.elamx"
_VALIDACION_DIR = _TAREA3_ROOT / "Herramienta_Tarea3" / "validacion_elamx"


# ---------------------------------------------------------------------------
# Grupo 1: Integridad de exportaciones en app/core/__init__.py
# ---------------------------------------------------------------------------


def test_core_exports_m1_and_m2_symbols() -> None:
    expected_m1 = {
        "ABDResult",
        "CLTResult",
        "CriticalPlyInfo",
        "DesignRequirements",
        "EngineeringConstants",
        "EngineeringConstantsSet",
        "FailureCriterion",
        "LPFStep",
        "Laminate",
        "LaminateFailureResult",
        "LayerABDInfo",
        "LayerCLTResult",
        "LoadCase",
        "MATERIALS",
        "Material",
        "Ply",
        "PlyFailureResult",
        "ProgressiveFailureResult",
        "RFResult",
        "ValidationCase",
        "assemble_ABD",
        "compute_Q",
        "compute_Qbar",
        "compute_T_eps",
        "compute_engineering_constants",
        "evaluate_laminate_failure",
        "evaluate_rf",
        "get_caso2_laminate",
        "get_design_case",
        "get_design_cases",
        "get_material_preset",
        "get_preset_materials",
        "get_validation_case",
        "get_validation_cases",
        "run_progressive_failure",
        "safe_parse_float",
        "solve_clt",
    }
    expected_m2 = {
        "ElamxProjectData",
        "load_elamx",
        "export_elamx",
        "InverseDesignConfig",
        "InverseDesignResult",
        "InverseCandidate",
        "Mandatory10Fields",
        "NSearchSummary",
        "GoverningRequirementInfo",
        "QuasiIsotropicComparison",
        "SequenceComparisonEntry",
        "UnbalancedComparison",
        "run_inverse_design",
        "compare_balanced_vs_unbalanced",
    }
    exported = set(core.__all__)
    assert expected_m1.issubset(exported)
    assert expected_m2.issubset(exported)
    for sym in expected_m1 | expected_m2:
        assert hasattr(core, sym)
    assert core.DesignRequirements is inv_mod.DesignRequirements


# ---------------------------------------------------------------------------
# Grupo 2: Los 11 Casos de Diseño de la Tabla 4
# ---------------------------------------------------------------------------


class TestInverseAll11Casos:
    @pytest.mark.parametrize("case_id", list(range(1, 12)))
    def test_tabla4_case_feasible_and_verified(self, case_id: int) -> None:
        lc = get_design_case(case_id)
        mat = get_material_preset(lc.material_name)
        assert lc.requirements is not None

        cfg = InverseDesignConfig(
            material=mat,
            N=lc.N_array,
            M=lc.M_array,
            requirements=lc.requirements,
        )
        res = run_inverse_design(cfg)

        assert res.feasible is True
        assert res.optimal is not None
        assert res.optimal_candidate is res.optimal

        opt = res.optimal
        lam = opt.laminate
        assert opt.n >= 8 and opt.n % 2 == 0
        assert lam.symmetric is True
        assert lam.with_middle_layer is False

        angles = [p.angle for p in lam.expanded_plies()]
        assert len(angles) == opt.n
        assert set(angles).issubset({0.0, 45.0, -45.0, 90.0})

        n0 = sum(1 for a in angles if a == 0.0)
        np45 = sum(1 for a in angles if a == 45.0)
        nn45 = sum(1 for a in angles if a == -45.0)
        n90 = sum(1 for a in angles if a == 90.0)
        assert np45 == nn45

        min_fam = math.ceil(0.10 * opt.n)
        assert n0 >= min_fam
        assert (np45 + nn45) >= min_fam
        assert n90 >= min_fam

        assert max_consecutive_plies(angles) <= 4
        assert opt.max_consecutive <= 4

        # Verificación independiente contra el motor CLT/falla canónico de M1
        clt_check = solve_clt(lam, lc.N_array, lc.M_array)
        eng_check = compute_engineering_constants(clt_check.abd)
        fail_check = evaluate_laminate_failure(clt_check, lam)
        assert fail_check.r_fpf is not None
        assert fail_check.r_fpf >= lc.requirements.r_min - 1e-12
        if lc.requirements.max_eps0 is not None:
            assert float(np.max(np.abs(clt_check.eps0))) <= lc.requirements.max_eps0 + 1e-12
        if lc.requirements.max_kappa_m is not None:
            assert float(np.max(np.abs(clt_check.kappa_m))) <= lc.requirements.max_kappa_m + 1e-12
        if lc.requirements.min_ex_gpa is not None:
            assert eng_check.with_poisson.Ex / 1000.0 >= lc.requirements.min_ex_gpa - 1e-12
        if lc.requirements.min_exf_gpa is not None:
            assert eng_check.with_poisson.Exf / 1000.0 >= lc.requirements.min_exf_gpa - 1e-12

        # Optimalidad en n mínimo: todo n < opt.n debe tener 0 factibles
        for summary in res.n_summaries:
            if summary.n < opt.n:
                assert summary.feasible_count == 0
            elif summary.n == opt.n:
                assert summary.feasible_count >= 1


# ---------------------------------------------------------------------------
# Grupo 3: Referencia Exacta Caso 2 y Análisis §5
# ---------------------------------------------------------------------------


class TestCaso2InverseAndSection5:
    def test_caso2_exact_optimum_and_section5_analyses(self) -> None:
        lc = get_design_case(2)
        mat_b = get_material_preset(lc.material_name)
        assert lc.requirements is not None

        res = run_inverse_design(
            InverseDesignConfig(
                material=mat_b,
                N=lc.N_array,
                M=lc.M_array,
                requirements=lc.requirements,
            )
        )
        assert res.feasible is True
        opt = res.optimal
        assert opt is not None
        assert opt.n == 12
        assert math.isclose(opt.total_thickness, 3.0, rel_tol=1e-12)
        assert opt.laminate.compact_notation() == "[(±45)₂/0/90]s"
        assert math.isclose(opt.r_fpf, 1.1504490142, rel_tol=1e-4)
        assert math.isclose(opt.max_eps0, 0.0029388489, rel_tol=1e-4)

        # Todas las 12 láminas empatadas en R_FPF con modo matriz
        assert len(opt.failure_result.critical_plies) == 12
        assert all(cp.mode == "matriz" for cp in opt.failure_result.critical_plies)

        # 10 campos obligatorios §2.4: R_FPF -> R_LPF
        m10 = res.mandatory_10_fields
        assert m10 is not None
        assert math.isclose(m10.r_fpf, 1.1504490142, rel_tol=1e-4)
        assert math.isclose(m10.r_lpf, 6.001500, rel_tol=1e-4)
        assert m10.ratio_lpf_fpf is not None
        assert math.isclose(m10.ratio_lpf_fpf, 5.2166588, rel_tol=1e-4)
        assert len(m10.progressive_failure_steps) == 2

        # Resúmenes por n (8, 10, 12)
        by_n = {s.n: s for s in res.n_summaries}
        assert set(by_n.keys()) == {8, 10, 12}
        assert by_n[8].evaluated == 3 and by_n[8].feasible_count == 0
        assert by_n[8].best_r is not None and math.isclose(by_n[8].best_r, 0.766966, rel_tol=1e-4)
        assert by_n[10].evaluated == 6 and by_n[10].feasible_count == 0
        assert by_n[10].best_r is not None and math.isclose(by_n[10].best_r, 0.835087, rel_tol=1e-4)
        assert by_n[12].evaluated == 12
        assert by_n[12].passed_strength == 6
        assert by_n[12].passed_stiffness == 12
        assert by_n[12].feasible_count == 6

        # §5.1 Requisito gobernante
        assert res.governing_requirement is not None
        assert res.governing_requirement.governing_name == "resistance"
        assert res.governing_requirement.previous_n_summary is not None
        assert res.governing_requirement.previous_n_summary.n == 10

        # §5.2 Cuasi-isótropo
        qi = res.quasi_isotropic_comparison
        assert qi is not None and qi.feasible_qi is True
        assert qi.n_qi == 16
        assert qi.h_qi_mm is not None and math.isclose(qi.h_qi_mm, 4.0, rel_tol=1e-12)
        assert qi.r_fpf_qi is not None and math.isclose(qi.r_fpf_qi, 1.533932, rel_tol=1e-3)
        assert qi.r_lpf_qi is not None and math.isclose(qi.r_lpf_qi, 8.002000, rel_tol=1e-3)
        assert qi.savings_plies == 4
        assert qi.savings_thickness_mm is not None and math.isclose(qi.savings_thickness_mm, 1.0, rel_tol=1e-12)
        assert qi.savings_pct is not None and math.isclose(qi.savings_pct, 25.0, rel_tol=1e-12)

        # §5.3 Comparación S1/S2/S3 para (2, 8, 2)
        assert len(res.s1_s2_s3_comparison) == 3
        s_map = {e.seq_type: e for e in res.s1_s2_s3_comparison}
        assert np.allclose(s_map["S1"].A, s_map["S2"].A, rtol=1e-10)
        assert np.allclose(s_map["S1"].A, s_map["S3"].A, rtol=1e-10)
        assert math.isclose(s_map["S1"].r_fpf, 1.150449, rel_tol=1e-4)
        assert math.isclose(s_map["S2"].r_fpf, 1.150449, rel_tol=1e-4)
        assert math.isclose(s_map["S3"].r_fpf, 1.150449, rel_tol=1e-4)
        assert math.isclose(s_map["S1"].exf_gpa, 13.3751, rel_tol=1e-3)
        assert math.isclose(s_map["S2"].exf_gpa, 24.276, rel_tol=1e-3)
        assert math.isclose(s_map["S3"].exf_gpa, 13.010, rel_tol=1e-3)

        # §5.4 Unicidad en n mínimo
        assert len(res.feasible_at_n_min) == 6


# ---------------------------------------------------------------------------
# Grupo 4: Paso 5 (Redistribución, fallback en el mismo n y escalado a n + 2)
# ---------------------------------------------------------------------------


class TestPaso5Redistribution:
    def test_paso5_triggers_and_succeeds_caso1_and_caso7(self) -> None:
        # Caso 1: S1/S2/S3 para (10,4,2) tienen >=5 consecutivas -> Paso 5 redistribuye a <=4
        lc1 = get_design_case(1)
        res1 = run_inverse_design(
            InverseDesignConfig(
                material=get_material_preset(lc1.material_name),
                N=lc1.N_array,
                M=lc1.M_array,
                requirements=lc1.requirements,  # type: ignore[arg-type]
            )
        )
        assert res1.feasible is True and res1.optimal is not None
        assert res1.optimal.n == 16
        assert res1.optimal.was_redistributed is True
        assert res1.optimal.counts == (10, 4, 2)
        assert res1.optimal.max_consecutive <= 4
        assert len(res1.redistribution_log) >= 1

        # Caso 7: (2,4,6) S1 tiene 90_3 | 90_3 = 6 consecutivas -> Paso 5 halla permutación <= 4 manteniendo max|kappa|<=1.5
        lc7 = get_design_case(7)
        res7 = run_inverse_design(
            InverseDesignConfig(
                material=get_material_preset(lc7.material_name),
                N=lc7.N_array,
                M=lc7.M_array,
                requirements=lc7.requirements,  # type: ignore[arg-type]
            )
        )
        assert res7.feasible is True and res7.optimal is not None
        assert res7.optimal.n == 12
        assert res7.optimal.was_redistributed is True
        assert res7.optimal.max_consecutive <= 4
        assert res7.optimal.max_kappa_m <= 1.5 + 1e-12

    def test_paso5_same_n_fallback_before_incrementing_n(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Si el primer candidato factible en n=12 falla Paso 5, debe probar el siguiente candidato en n=12 antes de ir a n=14
        lc7 = get_design_case(7)
        cfg = InverseDesignConfig(
            material=get_material_preset(lc7.material_name),
            N=lc7.N_array,
            M=lc7.M_array,
            requirements=lc7.requirements,  # type: ignore[arg-type]
            include_analysis=False,
        )
        orig_redist = inv_mod._redistribute_candidate
        calls = {"count": 0}

        def _fail_first_only(cand, evaluator, eps0, ex_gpa, max_eps0):
            calls["count"] += 1
            if calls["count"] == 1:
                return None
            return orig_redist(cand, evaluator, eps0, ex_gpa, max_eps0)

        monkeypatch.setattr(inv_mod, "_redistribute_candidate", _fail_first_only)
        res = run_inverse_design(cfg)
        assert calls["count"] >= 1
        assert res.feasible is True and res.optimal is not None
        # Debe resolver en el mismo n=12 (sin saltar a n=14)
        assert res.optimal.n == 12
        assert res.optimal.max_consecutive <= 4

    def test_paso5_escalates_to_n_plus_2_when_no_candidate_at_n_survives(self) -> None:
        # Con max_consecutive=2, M=(80,0,0) y max_kappa_m=1.33: en n=12 [0₃/±45/90]s cumple
        # requisitos previos a consecutivas (kappa=1.312 <= 1.33), falla Paso 5 y escala a n=14.
        mat_a = get_material_preset("A")
        cfg = InverseDesignConfig(
            material=mat_a,
            N=(0.0, 0.0, 0.0),
            M=(80.0, 0.0, 0.0),
            requirements=DesignRequirements(r_min=1.0, max_kappa_m=1.33),
            n_min=12,
            n_max=16,
            max_consecutive=2,
            include_analysis=False,
        )
        res = run_inverse_design(cfg)
        assert res.feasible is True and res.optimal is not None
        by_n = {s.n: s for s in res.n_summaries}
        assert by_n[12].passed_all_before_consec >= 1
        assert by_n[12].feasible_count == 0
        assert res.optimal.n == 14
        assert res.optimal.max_consecutive <= 2


# ---------------------------------------------------------------------------
# Grupo 5: Regla exacta del 10 % por familia (frontera n = 22)
# ---------------------------------------------------------------------------


class TestTenPercentBoundary:
    def test_exact_counts_at_n8_10_12_20_and_22(self) -> None:
        assert len(generate_family_counts(8, balanced=True)) == 1
        assert len(generate_family_counts(10, balanced=True)) == 2
        assert len(generate_family_counts(12, balanced=True)) == 4

        assert min_plies_per_family(20) == 2
        counts_20 = generate_family_counts(20, balanced=True)
        assert any(c[0] == 1 for c in counts_20)  # n_0 = 2 permitido (2/20 = 10%)
        assert any(c[3] == 1 for c in counts_20)  # n_90 = 2 permitido

        assert min_plies_per_family(22) == 3
        counts_22 = generate_family_counts(22, balanced=True)
        assert len(counts_22) > 0
        for h0, hp, hn, h90 in counts_22:
            assert 2 * h0 >= 4  # 2/22 = 9.09% < 10% prohibido -> mínimo par 4
            assert 2 * h90 >= 4
            assert 2 * (hp + hn) >= 4
            assert hp == hn


# ---------------------------------------------------------------------------
# Grupo 6: Modo opcional sin restricción de balance (§5.5)
# ---------------------------------------------------------------------------


class TestUnbalancedMode:
    def test_caso2_remains_balanced_and_zero_a16_a26(self) -> None:
        lc2 = get_design_case(2)
        comp = compare_balanced_vs_unbalanced(
            InverseDesignConfig(
                material=get_material_preset(lc2.material_name),
                N=lc2.N_array,
                M=lc2.M_array,
                requirements=lc2.requirements,  # type: ignore[arg-type]
                include_analysis=False,
            )
        )
        assert comp.n_balanced == 12
        assert comp.n_unbalanced == 12
        assert comp.A16_unbalanced is not None and abs(comp.A16_unbalanced) < 1e-9
        assert comp.A26_unbalanced is not None and abs(comp.A26_unbalanced) < 1e-9
        assert comp.gamma_xy0_unbalanced is not None and abs(comp.gamma_xy0_unbalanced) < 1e-12

    def test_caso5_unbalanced_reduces_n_with_nonzero_a16_a26(self) -> None:
        lc5 = get_design_case(5)
        comp = compare_balanced_vs_unbalanced(
            InverseDesignConfig(
                material=get_material_preset(lc5.material_name),
                N=lc5.N_array,
                M=lc5.M_array,
                requirements=lc5.requirements,  # type: ignore[arg-type]
                include_analysis=False,
            )
        )
        assert comp.n_balanced == 14
        assert comp.n_unbalanced == 12
        assert comp.savings_plies == 2
        assert comp.A16_unbalanced is not None and abs(comp.A16_unbalanced) > 1.0
        assert comp.A26_unbalanced is not None and abs(comp.A26_unbalanced) > 1.0
        assert (
            comp.gamma_xy0_uniaxial_unbalanced is not None
            and abs(comp.gamma_xy0_uniaxial_unbalanced) > 1e-6
        )
        opt_u = comp.unbalanced_result.optimal
        assert opt_u is not None
        assert opt_u.balanced is False
        assert opt_u.counts_detailed[1] != opt_u.counts_detailed[2]


# ---------------------------------------------------------------------------
# Grupo 7: 10 Campos (§2.4), Carga Nula, Validaciones y Diagnóstico Infactible
# ---------------------------------------------------------------------------


class TestMandatory10FieldsAndRobustness:
    def test_mandatory_10_fields_bending_case6(self) -> None:
        lc6 = get_design_case(6)
        res = run_inverse_design(
            InverseDesignConfig(
                material=get_material_preset(lc6.material_name),
                N=lc6.N_array,
                M=lc6.M_array,
                requirements=lc6.requirements,  # type: ignore[arg-type]
            )
        )
        assert res.feasible is True
        m10 = res.mandatory_10_fields
        assert isinstance(m10, Mandatory10Fields)
        assert m10.compact_notation == "[0₂/±45/90]s"
        assert len(m10.ply_order_angles) == m10.num_plies == 10
        assert math.isclose(m10.total_thickness_mm, 1.5, rel_tol=1e-12)
        for key in ("Ex", "Ey", "Gxy", "nuxy", "Exf", "Eyf", "Gxyf"):
            assert m10.effective_properties[key] is not None
        assert m10.effective_properties["Exf"] >= 60.0  # type: ignore[operator]
        assert len(m10.eps0) == 3 and len(m10.kappa_m) == 3
        assert max(abs(k) for k in m10.kappa_m) > 0.1
        assert m10.r_fpf >= 1.0
        assert len(m10.critical_plies) >= 1
        assert m10.r_lpf >= m10.r_fpf
        assert len(m10.progressive_failure_steps) >= 1

    def test_zero_load_does_not_crash_with_inf_rounding(self) -> None:
        mat_a = get_material_preset("A")
        cfg = InverseDesignConfig(
            material=mat_a,
            N=(0.0, 0.0, 0.0),
            M=(0.0, 0.0, 0.0),
            requirements=DesignRequirements(r_min=1.0, min_ex_gpa=50.0),
            n_min=8,
            n_max=10,
        )
        res = run_inverse_design(cfg)
        assert res.feasible is True and res.optimal is not None
        assert math.isinf(res.optimal.r_fpf)
        assert res.mandatory_10_fields is not None
        assert math.isinf(res.mandatory_10_fields.r_lpf)

    @pytest.mark.parametrize("criterion", [FailureCriterion.MAX_STRESS, FailureCriterion.TSAI_HILL])
    def test_other_failure_criteria_supported(self, criterion: FailureCriterion) -> None:
        lc2 = get_design_case(2)
        res = run_inverse_design(
            InverseDesignConfig(
                material=get_material_preset(lc2.material_name),
                N=lc2.N_array,
                M=lc2.M_array,
                requirements=lc2.requirements,  # type: ignore[arg-type]
                criterion=criterion,
                include_analysis=False,
            )
        )
        assert res.feasible is True and res.optimal is not None
        eval_m1 = evaluate_laminate_failure(res.optimal.clt_result, res.optimal.laminate)
        assert eval_m1.r_fpf is not None
        assert math.isclose(res.optimal.r_fpf, eval_m1.r_fpf, rel_tol=1e-9)

    def test_unsatisfiable_requirements_produce_spanish_diagnostic(self) -> None:
        mat_a = get_material_preset("A")
        cfg = InverseDesignConfig(
            material=mat_a,
            N=(50000.0, 0.0, 0.0),
            M=(0.0, 0.0, 0.0),
            requirements=DesignRequirements(r_min=1.0, max_eps0=0.002),
            n_min=8,
            n_max=12,
        )
        res = run_inverse_design(cfg)
        assert res.feasible is False
        assert res.optimal is None
        assert res.mandatory_10_fields is None
        assert [s.n for s in res.n_summaries] == [8, 10, 12]
        assert "n=8" in res.message and "n=12" in res.message
        assert "resistencia" in res.message.lower()

    def test_config_validation_rejects_invalid_inputs(self, material_v: Material, material_a: Material) -> None:
        with pytest.raises(ValueError, match="resistencias"):
            InverseDesignConfig(material=material_v)
        with pytest.raises(ValueError, match="par"):
            InverseDesignConfig(material=material_a, n_min=9)
        with pytest.raises(ValueError, match="mayor o igual a 8"):
            InverseDesignConfig(material=material_a, n_min=6)
        with pytest.raises(ValueError):
            InverseDesignConfig(material=material_a, n_min=12, n_max=10)
        with pytest.raises(ValueError):
            InverseDesignConfig(material=material_a, d=1.5)
        with pytest.raises(ValueError):
            InverseDesignConfig(material=material_a, max_consecutive=0)
        with pytest.raises(ValueError):
            InverseDesignConfig(material=material_a, ply_thickness=-0.1)


# ---------------------------------------------------------------------------
# Grupo 8: Lectura/Escritura .elamx, Referencias Reales y Seguridad XML
# ---------------------------------------------------------------------------


class TestElamxIO:
    def test_load_caso2_elamx_readonly_matches_stored_strains(self) -> None:
        proj = load_elamx(_CASO2_ELAMX)
        assert isinstance(proj, ElamxProjectData)
        assert len(proj.materials) == 2
        assert [m.name for m in proj.materials] == ["Material B", "Material B degradado"]
        assert proj.materials[1].nu12 == 0.0

        assert len(proj.laminates) == 3
        assert [l.name for l in proj.laminates] == [
            "New Laminate_01",
            "New Laminate_02",
            "New Laminate_03",
        ]
        assert len(proj.load_cases) == 3

        # New Laminate_02 y New Laminate_03 coinciden con las deformaciones almacenadas en Caso_2.elamx
        for lam_idx in (1, 2):
            lam = proj.laminates[lam_idx]
            lc = proj.load_cases[lam_idx]
            clt_res = solve_clt(lam, lc.N_array, lc.M_array)
            stored = proj.stored_strains[lc.name]
            assert np.allclose(clt_res.eps0[:2], stored[:2], rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize(
        ("filename", "val_code"),
        [
            ("V1.elamx", "V1"),
            ("V2.elamx", "V2"),
            ("V3.elamx", "V3"),
        ],
    )
    def test_load_validation_elamx_files_match_references(self, filename: str, val_code: str) -> None:
        proj = load_elamx(_VALIDACION_DIR / filename)
        assert len(proj.laminates) == 1
        assert len(proj.load_cases) == 1
        lam = proj.laminates[0]
        lc = proj.load_cases[0]
        ref = get_validation_case(val_code).reference_values

        clt_res = solve_clt(lam, lc.N_array, lc.M_array)
        eng = compute_engineering_constants(clt_res.abd)

        if "eps0_x" in ref:
            assert math.isclose(clt_res.eps0[0], ref["eps0_x"], rel_tol=1e-4)
        if "kappa_x_m" in ref:
            assert math.isclose(clt_res.kappa_m[0], ref["kappa_x_m"], rel_tol=1e-4)
        assert math.isclose(eng.with_poisson.Ex, ref["Ex_mpa"], rel_tol=1e-4)
        assert math.isclose(eng.with_poisson.Exf, ref["Exf_mpa"], rel_tol=1e-4)

        if val_code == "V3":
            prog = run_progressive_failure(lam, lc.N_array, lc.M_array)
            assert math.isclose(prog.r_fpf, ref["r_fpf"], rel_tol=1e-4)
            assert math.isclose(prog.r_lpf, ref["r_lpf"], rel_tol=1e-4)

    def test_load_caso2_validation_elamx_matches_lpf(self) -> None:
        proj = load_elamx(_VALIDACION_DIR / "Caso2.elamx")
        lam = proj.laminates[0]
        lc = proj.load_cases[0]
        prog = run_progressive_failure(lam, lc.N_array, lc.M_array)
        assert math.isclose(prog.r_fpf, 1.150449, rel_tol=1e-4)
        assert math.isclose(prog.r_lpf, 6.001500, rel_tol=1e-4)

    def test_material_v_without_strengths_and_zero_strengths_roundtrip(
        self, material_v: Material, v1_laminate: Laminate
    ) -> None:
        v1_lc = get_validation_case("V1").load_case
        xml_str = export_elamx([material_v], [v1_laminate], [v1_lc])
        reloaded = load_elamx(xml_str)
        assert len(reloaded.materials) == 1
        assert reloaded.materials[0].has_strengths is False

        # XML con resistencias en 0.0 explícitas también se mapea a has_strengths == False
        zero_strength_xml = """<?xml version="1.0" encoding="UTF-8"?>
<elamx version="1">
    <materials>
        <material class="de.elamx.laminate.DefaultMaterial" name="ZeroMat" uuid="u1">
            <Epar>160000.0</Epar>
            <Enor>8000.0</Enor>
            <nue12>0.3</nue12>
            <G>4500.0</G>
            <RParTen>0.0</RParTen>
            <RParCom>0.0</RParCom>
            <RNorTen>0.0</RNorTen>
            <RNorCom>0.0</RNorCom>
            <RShear>0.0</RShear>
        </material>
    </materials>
    <laminates/>
</elamx>"""
        zero_proj = load_elamx(zero_strength_xml)
        assert zero_proj.materials[0].has_strengths is False

    def test_full_export_load_roundtrip_preserves_clt_and_criteria(self, material_a: Material) -> None:
        lam_sym = Laminate(
            name="Simétrico Mixto",
            plies=[
                Ply(0.0, 0.15, material_a, FailureCriterion.TSAI_WU),
                Ply(45.0, 0.15, material_a, FailureCriterion.MAX_STRESS),
                Ply(90.0, 0.15, material_a, FailureCriterion.TSAI_HILL),
            ],
            symmetric=True,
            with_middle_layer=True,
            offset=0.05,
            invert_z=True,
        )
        lam_asym = Laminate(
            name="Asimétrico",
            plies=[
                Ply(0.0, 0.20, material_a, FailureCriterion.TSAI_WU),
                Ply(90.0, 0.15, material_a, FailureCriterion.MAX_STRESS),
            ],
            symmetric=False,
        )
        lc1 = LoadCase(
            name="Simétrico Mixto — Carga Mixta",
            N=(100.0, 0.0, 20.0),
            M=(10.0, 0.0, 0.0),
            prescribed_strain_mask=(False, True, False, False, False, False),
            prescribed_strain_vals=(0.0, -0.0005, 0.0, 0.0, 0.0, 0.0),
        )
        lc2 = LoadCase(
            name="Asimétrico — Flexión",
            N=(0.0, 0.0, 0.0),
            M=(25.0, 0.0, 0.0),
        )
        xml_out = export_elamx([material_a], [lam_sym, lam_asym], [lc1, lc2])
        reloaded = load_elamx(xml_out.encode("utf-8"))

        assert len(reloaded.laminates) == 2
        assert len(reloaded.load_cases) == 2

        for orig_lam, orig_lc, new_lam, new_lc in zip(
            [lam_sym, lam_asym], [lc1, lc2], reloaded.laminates, reloaded.load_cases
        ):
            assert new_lam.symmetric == orig_lam.symmetric
            assert new_lam.with_middle_layer == orig_lam.with_middle_layer
            assert math.isclose(new_lam.offset, orig_lam.offset, rel_tol=1e-12)
            assert new_lam.invert_z == orig_lam.invert_z
            assert [p.criterion for p in new_lam.plies] == [p.criterion for p in orig_lam.plies]

            r_orig = solve_clt(
                orig_lam,
                orig_lc.N_array,
                orig_lc.M_array,
                orig_lc.prescribed_strain_mask,
                orig_lc.prescribed_strain_vals,
            )
            r_new = solve_clt(
                new_lam,
                new_lc.N_array,
                new_lc.M_array,
                new_lc.prescribed_strain_mask,
                new_lc.prescribed_strain_vals,
            )
            assert np.allclose(r_orig.eps0, r_new.eps0, rtol=1e-12, atol=1e-12)
            assert np.allclose(r_orig.kappa, r_new.kappa, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        "bad_xml",
        [
            "<elamx><unclosed></elamx>",
            "<other version='1'/>",
            "<!DOCTYPE foo [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]><elamx/>",
            "<elamx><materials><material name='M' uuid='u1'><Enor>10</Enor><nue12>0.3</nue12><G>5</G></material></materials><laminates/></elamx>",
            "<elamx><materials><material name='M' uuid='u1'><Epar>100</Epar><Enor>10</Enor><nue12>0.3</nue12><G>5</G><RParTen>100</RParTen></material></materials><laminates/></elamx>",
            "<elamx><materials><material name='M' uuid='u1'><Epar>100</Epar><Enor>10</Enor><nue12>0.3</nue12><G>5</G><RParTen>-10</RParTen></material></materials><laminates/></elamx>",
            "<elamx><materials/><laminates><laminate name='L'><layer><thickness>0.15</thickness><angle>0</angle><material>missing-uuid</material></layer></laminate></laminates></elamx>",
        ],
    )
    def test_malformed_and_xxe_xml_rejected(self, bad_xml: str) -> None:
        with pytest.raises(ValueError):
            load_elamx(bad_xml)

    def test_missing_file_path_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_elamx(tmp_path / "no_existe.elamx")
