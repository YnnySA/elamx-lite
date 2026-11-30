"""Pruebas unitarias para criterios de falla, empates RF y fallo progresivo (R_FPF -> R_LPF)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.clt import solve_clt
from core.failure import (
    evaluate_laminate_failure,
    evaluate_rf,
    run_progressive_failure,
)
from core.models import FailureCriterion, Laminate, Material, Ply
from core.presets import get_design_case, get_validation_case


class TestIndividualCriteria:
    @pytest.mark.parametrize(
        "criterion",
        [FailureCriterion.TSAI_WU, FailureCriterion.MAX_STRESS, FailureCriterion.TSAI_HILL],
    )
    def test_uniaxial_and_pure_shear_exact_values(
        self, material_a: Material, criterion: FailureCriterion
    ) -> None:
        assert math.isclose(evaluate_rf((150.0, 0.0, 0.0), material_a, criterion).rf, 10.0, rel_tol=1e-9)  # type: ignore[union-attr]
        assert math.isclose(evaluate_rf((-120.0, 0.0, 0.0), material_a, criterion).rf, 10.0, rel_tol=1e-9)  # type: ignore[union-attr]
        assert math.isclose(evaluate_rf((0.0, 25.0, 0.0), material_a, criterion).rf, 2.0, rel_tol=1e-9)  # type: ignore[union-attr]
        assert math.isclose(evaluate_rf((0.0, -100.0, 0.0), material_a, criterion).rf, 2.0, rel_tol=1e-9)  # type: ignore[union-attr]
        assert math.isclose(evaluate_rf((0.0, 0.0, 35.0), material_a, criterion).rf, 2.0, rel_tol=1e-9)  # type: ignore[union-attr]

    def test_combined_stress_all_three_criteria(self, material_a: Material) -> None:
        s = (152.7777778, 13.8888889, -20.2104)
        rf_ms = evaluate_rf(s, material_a, FailureCriterion.MAX_STRESS)
        rf_th = evaluate_rf(s, material_a, FailureCriterion.TSAI_HILL)
        rf_tw = evaluate_rf(s, material_a, FailureCriterion.TSAI_WU)
        assert rf_ms is not None and rf_th is not None and rf_tw is not None
        assert math.isclose(rf_ms.rf, 3.46356331, rel_tol=1e-6)
        assert math.isclose(rf_th.rf, 2.42570972, rel_tol=1e-6)
        assert math.isclose(rf_tw.rf, 2.37917436, rel_tol=1e-6)

    def test_tsai_wu_edge_cases_and_material_v_none(self, material_a: Material, material_v: Material) -> None:
        assert evaluate_rf((100.0, 10.0, 5.0), material_v, FailureCriterion.TSAI_WU) is None

        zero = evaluate_rf((0.0, 0.0, 0.0), material_a, FailureCriterion.TSAI_WU)
        assert zero is not None and math.isinf(zero.rf) and zero.mode == "Sin falla"

        # Estabilidad numérica para L grande positivo y F12* cercano a 0 (sin cancelación)
        mat_asym = Material(
            name="AsimF",
            E1=100000.0,
            E2=10000.0,
            nu12=0.3,
            G12=5000.0,
            Xt=100.0,
            Xc=100000.0,
            Yt=50.0,
            Yc=500.0,
            S=50.0,
            f12_star=0.0,
        )
        res = evaluate_rf((1.0, 0.0, 0.0), mat_asym, FailureCriterion.TSAI_WU)
        assert res is not None and math.isclose(res.rf, 100.0, rel_tol=1e-9)


class TestLaminateFailureAndTies:
    def test_v1_without_strengths_returns_none_r_fpf(self, v1_laminate: Laminate) -> None:
        vc = get_validation_case("V1")
        clt_res = solve_clt(v1_laminate, vc.load_case.N_array, vc.load_case.M_array)
        fail = evaluate_laminate_failure(clt_res, v1_laminate)
        assert fail.has_failure_data is False
        assert fail.r_fpf is None
        assert fail.critical_plies == []

    def test_v3_fpf_matches_reference(self, v3_laminate: Laminate) -> None:
        vc = get_validation_case("V3")
        clt_res = solve_clt(v3_laminate, vc.load_case.N_array, vc.load_case.M_array)
        fail = evaluate_laminate_failure(clt_res, v3_laminate)

        assert fail.has_failure_data is True
        assert fail.r_fpf is not None
        assert math.isclose(fail.r_fpf, 1.598410, rel_tol=1e-4)
        assert [c.ply_index for c in fail.critical_plies] == [4, 5]
        assert all(c.mode == "matriz" and c.angle == 90.0 for c in fail.critical_plies)

    def test_caso2_reports_all_12_tied_plies_without_truncation(self, caso2_laminate: Laminate) -> None:
        c2 = get_design_case(2)
        clt_res = solve_clt(caso2_laminate, c2.N_array, c2.M_array)
        fail = evaluate_laminate_failure(clt_res, caso2_laminate)

        assert fail.has_failure_data is True
        assert fail.r_fpf is not None
        assert math.isclose(fail.r_fpf, 1.1504490142, rel_tol=1e-4)
        assert len(fail.critical_plies) == 12
        assert [c.ply_index for c in fail.critical_plies] == list(range(1, 13))
        assert all(c.mode == "matriz" for c in fail.critical_plies)

    def test_bending_distinguishes_sup_and_inf_faces(self, material_a: Material) -> None:
        plies, sym = Laminate.parse_layup_string("[0/90]s", material_a, 0.15)
        lam = Laminate("Flex", plies, symmetric=sym)
        clt_res = solve_clt(lam, np.zeros(3), np.array([50.0, 0.0, 0.0]))
        fail = evaluate_laminate_failure(clt_res, lam)

        # Lámina 1 (z_sup > 0, tracción) vs Lámina 4 (z_inf < 0, compresión):
        # por asimetría de resistencias (Yt=50 < Yc=200, Xc=1200 < Xt=1500), RF en 1 y 4 difieren
        p1, p4 = fail.ply_results[0], fail.ply_results[3]
        assert p1.rf_sup is not None and p1.rf_inf is not None
        assert p4.rf_sup is not None and p4.rf_inf is not None
        assert p1.rf_sup < p1.rf_inf
        assert p1.critical_face == "sup"
        assert p4.critical_face == "inf"
        assert p1.submode == "Fibra Tracción"
        assert p4.submode == "Fibra Compresión"
        assert p1.rf is not None and p4.rf is not None
        assert p1.rf < p4.rf

    def test_zero_load_fpf_is_inf_and_no_critical_plies(self, v3_laminate: Laminate) -> None:
        clt_res = solve_clt(v3_laminate, np.zeros(3), np.zeros(3))
        fail = evaluate_laminate_failure(clt_res, v3_laminate)
        assert fail.r_fpf is not None and math.isinf(fail.r_fpf)
        assert fail.critical_plies == []


class TestProgressiveFailure:
    def test_v3_progressive_failure_matches_reference(self, v3_laminate: Laminate) -> None:
        vc = get_validation_case("V3")
        lpf = run_progressive_failure(v3_laminate, vc.load_case.N_array, vc.load_case.M_array, d=1e-3)

        assert lpf.terminated_zero_load is False
        assert lpf.terminated_all_matrix_zero_fiber is False
        assert len(lpf.steps) == 3

        s1, s2, s3 = lpf.steps
        assert math.isclose(s1.load_factor, 1.598408, rel_tol=1e-4)
        assert s1.failed_plies == [4, 5]
        assert s1.mode == "matriz"

        assert math.isclose(s2.load_factor, 2.284776, rel_tol=1e-4)
        assert s2.failed_plies == [2, 3, 6, 7]
        assert s2.mode == "matriz"

        assert math.isclose(s3.load_factor, 3.018376, rel_tol=1e-4)
        assert s3.failed_plies == [1, 8]
        assert s3.mode == "fibra"

        assert math.isclose(lpf.r_fpf, 1.598408, rel_tol=1e-4)
        assert math.isclose(lpf.r_lpf, 3.018376, rel_tol=1e-4)
        assert lpf.ratio_lpf_fpf is not None
        assert math.isclose(lpf.ratio_lpf_fpf, 3.018376 / 1.598408, rel_tol=1e-4)

    def test_caso2_progressive_failure_matches_reference(self, caso2_laminate: Laminate) -> None:
        c2 = get_design_case(2)
        lpf = run_progressive_failure(caso2_laminate, c2.N_array, c2.M_array, d=1e-3)

        assert len(lpf.steps) == 2
        assert math.isclose(lpf.r_fpf, 1.150449, rel_tol=1e-4)
        assert lpf.steps[0].failed_plies == list(range(1, 13))
        assert lpf.steps[0].mode == "matriz"

        assert math.isclose(lpf.r_lpf, 6.001500, rel_tol=1e-4)
        assert lpf.steps[1].failed_plies == list(range(1, 13))
        assert lpf.steps[1].mode == "fibra"

    def test_monotonic_load_factor_when_post_degradation_rf_drops(self, material_a: Material) -> None:
        # [90_3/0]s bajo tracción en x: al degradar matriz en 90°, el 0° puede sobrecargarse
        plies, sym = Laminate.parse_layup_string("[90_3/0]s", material_a, 0.15)
        lam = Laminate("Monotono", plies, symmetric=sym)
        lpf = run_progressive_failure(lam, np.array([150.0, 0.0, 0.0]), np.zeros(3), d=1e-3)
        factors = [s.load_factor for s in lpf.steps]
        assert all(factors[i] >= factors[i - 1] for i in range(1, len(factors)))

    def test_total_matrix_failure_with_zero_sigma1_terminates_safely(self, material_a: Material) -> None:
        # Caso A: [0]_4 bajo tracción transversal pura Ny=100 kN/m (sigma1 == 0 exacto)
        plies_0, _ = Laminate.parse_layup_string("[0_4]", material_a, 0.15)
        lam_0 = Laminate("Uni0", plies_0, symmetric=False)
        res_0 = run_progressive_failure(lam_0, np.array([0.0, 100.0, 0.0]), np.zeros(3), d=1e-3)
        assert res_0.terminated_all_matrix_zero_fiber is True
        assert math.isfinite(res_0.r_fpf)
        assert math.isinf(res_0.r_lpf)
        assert res_0.ratio_lpf_fpf is None
        assert len(res_0.steps) == 1

        # Caso B: [0/90]s bajo corte puro Nxy=100 kN/m (ruido numérico en cos(90°) no debe dar R_LPF ~ 1e16)
        plies_090, sym_090 = Laminate.parse_layup_string("[0/90]s", material_a, 0.15)
        lam_090 = Laminate("CrossPlyShear", plies_090, symmetric=sym_090)
        res_shear = run_progressive_failure(lam_090, np.array([0.0, 0.0, 100.0]), np.zeros(3), d=1e-3)
        assert res_shear.terminated_all_matrix_zero_fiber is True
        assert math.isfinite(res_shear.r_fpf)
        assert math.isinf(res_shear.r_lpf)
        assert res_shear.ratio_lpf_fpf is None
        assert len(res_shear.steps) == 1

    def test_zero_load_and_missing_strengths_guards(
        self, v3_laminate: Laminate, v1_laminate: Laminate, material_a: Material
    ) -> None:
        res_zero = run_progressive_failure(v3_laminate, np.zeros(3), np.zeros(3))
        assert res_zero.terminated_zero_load is True
        assert math.isinf(res_zero.r_fpf)
        assert math.isinf(res_zero.r_lpf)
        assert res_zero.steps == []

        with pytest.raises(ValueError):
            run_progressive_failure(v1_laminate, np.array([100.0, 0.0, 0.0]), np.zeros(3))

        with pytest.raises(ValueError):
            run_progressive_failure(v3_laminate, np.array([100.0, 0.0, 0.0]), np.zeros(3), d=1.0)

        with pytest.raises(ValueError):
            run_progressive_failure(v3_laminate, np.array([100.0, 0.0, 0.0]), np.zeros(3), max_steps=0)

        # Laminado asimétrico [0/90] debe ejecutarse sin fallos
        lam_asym = Laminate("AsymLPF", [Ply(0.0, 0.15, material_a), Ply(90.0, 0.15, material_a)])
        res_asym = run_progressive_failure(lam_asym, np.array([100.0, 0.0, 0.0]), np.zeros(3))
        assert len(res_asym.steps) >= 1
        assert math.isfinite(res_asym.r_fpf)
