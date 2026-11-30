"""Pruebas unitarias para modelos, validadores físicos, presets y motor CLT."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from core.clt import (
    assemble_ABD,
    compute_Q,
    compute_Qbar,
    compute_T_eps,
    compute_engineering_constants,
    solve_clt,
)
from core.models import (
    DesignRequirements,
    FailureCriterion,
    Laminate,
    LoadCase,
    Material,
    Ply,
    safe_parse_float,
)
from core.presets import (
    MATERIALS,
    get_design_case,
    get_design_cases,
    get_material_preset,
    get_preset_materials,
    get_validation_case,
)


def test_core_has_zero_streamlit_imports() -> None:
    core_dir = Path(__file__).resolve().parents[2] / "app" / "core"
    for py_file in core_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), f"Import prohibido en {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), f"Import prohibido en {py_file.name}"


class TestSafeParseFloat:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("0,28", 0.28),
            ("-0,5", -0.5),
            (" 140.0 ", 140.0),
            ("1,5e3", 1500.0),
            ("-2.5E-2", -0.025),
            (42, 42.0),
            (0.0, 0.0),
        ],
    )
    def test_valid_inputs(self, raw: str | int | float, expected: float) -> None:
        assert math.isclose(safe_parse_float(raw), expected, rel_tol=1e-12)

    @pytest.mark.parametrize(
        "invalid",
        [
            "",
            "   ",
            "abc",
            "nan",
            "inf",
            "-inf",
            float("nan"),
            float("inf"),
            "1.500,25",
            "1,500.25",
            "1.2.3",
            "1,2,3",
            "1_000",
            "1 000",
            True,
            False,
            None,
        ],
    )
    def test_invalid_inputs_raise_value_error(self, invalid: object) -> None:
        with pytest.raises(ValueError):
            safe_parse_float(invalid)  # type: ignore[arg-type]


class TestMaterialAndModelsValidation:
    def test_material_v_without_strengths_accepted(self, material_v: Material) -> None:
        assert material_v.has_strengths is False
        assert math.isclose(material_v.nu21, 0.30 * (8000.0 / 160000.0), rel_tol=1e-12)

    def test_material_zero_poisson_accepted_for_degradation(self) -> None:
        mat = Material(
            name="Degradado",
            E1=40000.0,
            E2=10.0,
            nu12=0.0,
            G12=4.0,
            Xt=1000.0,
            Xc=700.0,
            Yt=40.0,
            Yc=140.0,
            S=60.0,
        )
        assert mat.nu21 == 0.0
        assert mat.has_strengths is True

    @pytest.mark.parametrize(
        "overrides",
        [
            {"name": "   "},
            {"E1": 0.0},
            {"E1": -100.0},
            {"E2": 0.0},
            {"G12": -5.0},
            {"default_thickness": 0.0},
            {"Xt": 0.0},
            {"Xc": -10.0},
            {"Yt": 0.0},
            {"Yc": -1.0},
            {"S": 0.0},
            {"Xt": None},  # resistencias parciales
            {"f12_star": 1.0},
            {"f12_star": -1.0},
            {"f12_star": 1.2},
            {"E1": 10000.0, "E2": 2500.0, "nu12": 2.5},  # 1 - nu12^2 * (E2/E1) <= 0
            {"E1": float("nan")},
        ],
    )
    def test_invalid_material_rejected(self, overrides: dict[str, object]) -> None:
        base: dict[str, object] = {
            "name": "Test",
            "E1": 140000.0,
            "E2": 10000.0,
            "nu12": 0.3,
            "G12": 5000.0,
            "Xt": 1500.0,
            "Xc": 1200.0,
            "Yt": 50.0,
            "Yc": 200.0,
            "S": 70.0,
            "f12_star": -0.5,
            "default_thickness": 0.15,
        }
        base.update(overrides)
        with pytest.raises(ValueError):
            Material(**base)  # type: ignore[arg-type]

    def test_layup_parser_and_compact_notation(self, material_a: Material, material_b: Material) -> None:
        plies, sym = Laminate.parse_layup_string("[0/±45/90]s", material_a, 0.15)
        assert sym is True
        assert [p.angle for p in plies] == [0.0, 45.0, -45.0, 90.0]
        lam = Laminate("V3", plies, symmetric=sym)
        assert [p.angle for p in lam.expanded_plies()] == [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
        assert lam.compact_notation() == "[0/±45/90]s"

        plies2, sym2 = Laminate.parse_layup_string("[(±45)2/0/90]s", material_b, 0.25)
        assert sym2 is True
        assert [p.angle for p in plies2] == [45.0, -45.0, 45.0, -45.0, 0.0, 90.0]
        lam2 = Laminate("C2", plies2, symmetric=sym2)
        assert lam2.num_plies == 12
        assert lam2.compact_notation() == "[(±45)₂/0/90]s"

        plies3, sym3 = Laminate.parse_layup_string("[0_2/±45/90₂]s", material_a, 0.15)
        assert sym3 is True
        lam3 = Laminate("Repeat", plies3, symmetric=sym3)
        assert lam3.compact_notation() == "[0₂/±45/90₂]s"

        plies_dec, sym_dec = Laminate.parse_layup_string("[22,5/-22,5]", material_a, 0.15)
        assert sym_dec is False
        assert [p.angle for p in plies_dec] == [22.5, -22.5]

    def test_laminate_with_middle_layer_and_invert_z(self, material_a: Material) -> None:
        lam_mid = Laminate(
            "Mid",
            [Ply(0.0, 0.15, material_a), Ply(90.0, 0.15, material_a)],
            symmetric=True,
            with_middle_layer=True,
        )
        assert [p.angle for p in lam_mid.expanded_plies()] == [0.0, 90.0, 0.0]
        assert math.isclose(lam_mid.total_thickness, 0.45, rel_tol=1e-12)

        lam_inv = Laminate(
            "AsymInv",
            [Ply(0.0, 0.15, material_a), Ply(90.0, 0.15, material_a)],
            symmetric=False,
            invert_z=True,
        )
        assert [p.angle for p in lam_inv.expanded_plies()] == [90.0, 0.0]
        abd_inv = assemble_ABD(lam_inv)
        assert math.isclose(abd_inv.layers[0].z_mid, 0.075, rel_tol=1e-12)
        assert math.isclose(abd_inv.layers[1].z_mid, -0.075, rel_tol=1e-12)

    @pytest.mark.parametrize(
        ("text", "expected_angles", "expected_sym"),
        [
            ("[±45₂/0]s", [45.0, -45.0, 45.0, -45.0, 0.0], True),
            ("[∓45₂/0]s", [-45.0, 45.0, -45.0, 45.0, 0.0], True),
            ("[+-45₂/0]s", [45.0, -45.0, 45.0, -45.0, 0.0], True),
            ("[-+45₂/0]s", [-45.0, 45.0, -45.0, 45.0, 0.0], True),
            ("[±0,5₂/90]s", [0.5, -0.5, 0.5, -0.5, 90.0], True),
            ("[±45.0₂/0]s", [45.0, -45.0, 45.0, -45.0, 0.0], True),
            ("[(±45₂)/0]s", [45.0, -45.0, 45.0, -45.0, 0.0], True),
            ("[((0/90)2)/45]s", [0.0, 90.0, 0.0, 90.0, 45.0], True),
            (
                "[((±45)2/0)2]s",
                [45.0, -45.0, 45.0, -45.0, 0.0, 45.0, -45.0, 45.0, -45.0, 0.0],
                True,
            ),
            ("[((0;90)₂);±45₂]s", [0.0, 90.0, 0.0, 90.0, 45.0, -45.0, 45.0, -45.0], True),
        ],
    )
    def test_layup_parser_unicode_pm_subscripts_and_nested_parens(
        self,
        text: str,
        expected_angles: list[float],
        expected_sym: bool,
        material_a: Material,
    ) -> None:
        plies, sym = Laminate.parse_layup_string(text, material_a, 0.15)
        assert sym is expected_sym
        assert [p.angle for p in plies] == expected_angles

    @pytest.mark.parametrize(
        "bad_text",
        [
            "",
            "[]",
            "[0//90]s",
            "[0/abc]s",
            "[(±45)0]s",
            "[0/90",
            "[±45₀/0]s",
            "[∓45₀/0]s",
            "[±45_0/0]s",
            "[±45_-2/0]s",
            "[((0/90)0)/45]s",
            "[((0/90)2/45]s",
            "[(0/90))/45]s",
            "[(0/90)(45)]s",
            "[((0//90)2)/45]s",
        ],
    )
    def test_layup_parser_invalid_raises(self, bad_text: str, material_a: Material) -> None:
        with pytest.raises(ValueError):
            Laminate.parse_layup_string(bad_text, material_a, 0.15)

    def test_design_requirements_and_presets(self) -> None:
        with pytest.raises(ValueError):
            DesignRequirements(r_min=0.0)
        with pytest.raises(ValueError):
            DesignRequirements(max_eps0=-0.01)

        presets = get_preset_materials()
        assert set(presets.keys()) == {"Material A", "Material B", "Material V"}
        assert get_material_preset("A").E1 == 140000.0
        assert get_material_preset("B").default_thickness == 0.25
        assert len(MATERIALS) == 3

        cases = get_design_cases()
        assert len(cases) == 11
        c6 = get_design_case(6)
        assert c6.M == (150.0, 0.0, 0.0)
        assert c6.requirements is not None and c6.requirements.min_exf_gpa == 60.0


class TestCLTPrecisionAgainstElamX:
    def test_v1_precision_within_0_01_percent(self, v1_laminate: Laminate) -> None:
        vc = get_validation_case("V1")
        res = solve_clt(v1_laminate, vc.load_case.N_array, vc.load_case.M_array)
        eng = compute_engineering_constants(res.abd)

        assert res.is_asymmetric is False
        assert np.isclose(res.abd.A[0, 0], 67503.8, rtol=1e-4)
        assert np.isclose(res.abd.A[1, 1], 67503.8, rtol=1e-4)
        assert np.isclose(res.abd.D[0, 0], 6043.2, rtol=1e-4)

        assert np.isclose(res.eps0[0], 1.4826091026688452e-3, rtol=1e-4)
        assert np.isclose(res.eps0[1], -4.236026007625272e-5, rtol=1e-4)
        assert np.isclose(res.eps0[2], 0.0, atol=1e-12)
        assert np.allclose(res.kappa, 0.0, atol=1e-12)

        assert np.isclose(eng.with_poisson.Ex, 84310.8273, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Ey, 84310.8273, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Gxy, 4500.0, rtol=1e-4)
        assert np.isclose(eng.with_poisson.nuxy or 0.0, 0.02857, rtol=1e-3)
        assert np.isclose(eng.with_poisson.Exf, 141423.0705, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Eyf, 27081.0135, rtol=1e-4)

        assert np.isclose(eng.without_poisson.Ex, 84379.7, rtol=1e-4)
        assert np.isclose(eng.without_poisson.Exf, 141637.4, rtol=1e-4)
        assert eng.without_poisson.nuxy is None
        assert eng.without_poisson.nuxyf is None

        assert np.allclose(res.layers[0].sigma_12_sup, [238.188, 3.23393, 0.0], rtol=1e-4, atol=1e-6)
        assert np.allclose(res.layers[1].sigma_12_sup, [-3.23393, 11.8124, 0.0], rtol=1e-4, atol=1e-6)

    def test_v2_bending_precision_within_0_01_percent(self, v2_laminate: Laminate) -> None:
        vc = get_validation_case("V2")
        res = solve_clt(v2_laminate, vc.load_case.N_array, vc.load_case.M_array)
        eng = compute_engineering_constants(res.abd)

        assert np.allclose(res.eps0, 0.0, atol=1e-12)
        assert np.isclose(res.kappa_m[0], 2.947582685512125, rtol=1e-4)
        assert np.isclose(res.kappa_m[1], -1.6582805652402481, rtol=1e-4)
        assert np.isclose(res.kappa_m[2], -0.7143377637207565, rtol=1e-4)

        assert np.isclose(res.abd.D[0, 0], 18330.2, rtol=1e-4)
        assert np.isclose(res.abd.D[0, 1], 1903.8, rtol=1e-4)
        assert np.isclose(res.abd.D[1, 1], 2857.9, rtol=1e-4)
        assert np.isclose(res.abd.D[0, 2], 1221.5, rtol=1e-4)
        assert np.isclose(res.abd.D[1, 2], 1221.5, rtol=1e-4)
        assert np.isclose(res.abd.D[2, 2], 2204.7, rtol=1e-4)

        assert np.isclose(eng.with_poisson.Exf, 117798.9761, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Eyf, 14554.1780, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Gxyf, 11616.9180, rtol=1e-4)
        assert np.isclose(eng.with_poisson.nuxyf or 0.0, 0.56259, rtol=1e-4)

        assert np.allclose(
            res.layers[0].sigma_12_sup, [281.848, -3.73202, -1.92871], rtol=1e-4, atol=1e-6
        )
        assert np.allclose(res.layers[2].sigma_12_inf, [0.0, 0.0, 0.0], atol=1e-10)

    def test_v3_precision_within_0_01_percent(self, v3_laminate: Laminate) -> None:
        vc = get_validation_case("V3")
        res = solve_clt(v3_laminate, vc.load_case.N_array, vc.load_case.M_array)
        eng = compute_engineering_constants(res.abd)

        assert np.isclose(res.eps0[0], 3.082546497516858e-3, rtol=1e-4)
        assert np.isclose(res.eps0[1], -9.595306245009848e-4, rtol=1e-4)
        assert np.isclose(res.eps0[2], 0.0, atol=1e-12)

        assert np.isclose(eng.with_poisson.Ex, 54067.8516, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Ey, 54067.8516, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Gxy, 20616.4630, rtol=1e-4)
        assert np.isclose(eng.with_poisson.nuxy or 0.0, 0.31128, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Exf, 89742.5339, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Eyf, 21978.8549, rtol=1e-4)

        assert np.allclose(res.layers[3].sigma_12_sup, [-125.8960, 28.1277, 0.0], rtol=1e-4, atol=1e-6)

    def test_caso2_and_degraded_material_b_precision(self, caso2_laminate: Laminate) -> None:
        c2 = get_design_case(2)
        res = solve_clt(caso2_laminate, c2.N_array, c2.M_array)
        eng = compute_engineering_constants(res.abd)

        assert np.isclose(res.eps0[0], 2.9388489208633088e-3, rtol=1e-6)
        assert np.isclose(res.eps0[1], 2.9388489208633083e-3, rtol=1e-6)
        assert np.isclose(eng.with_poisson.Ex, 17715.0639, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Exf, 13375.1456, rtol=1e-4)

        for layer in res.layers:
            assert np.allclose(layer.sigma_12_sup, [128.297, 38.3693, 0.0], rtol=1e-4, atol=1e-6)

        # Contraste directo con New Laminate_03 de Caso_2.elamx (Material B degradado d=1e-3)
        mat_b_deg = Material(
            name="Material B degradado",
            E1=40000.0,
            E2=10.0,
            nu12=0.0,
            G12=4.0,
            Xt=1000.0,
            Xc=700.0,
            Yt=40.0,
            Yc=140.0,
            S=60.0,
            default_thickness=0.25,
        )
        plies_deg, sym_deg = Laminate.parse_layup_string("[(±45)2/0/90]s", mat_b_deg, 0.25)
        lam_deg = Laminate("New Laminate_03", plies_deg, symmetric=sym_deg)
        res_deg = solve_clt(lam_deg, c2.N_array, c2.M_array)
        assert np.isclose(res_deg.eps0[0], 0.004165625260351579, rtol=1e-9)

    def test_qbar_matches_transformation_identity(self, material_a: Material) -> None:
        Q = compute_Q(material_a)
        for ang in (-45.0, 0.0, 30.0, 45.0, 90.0):
            T = compute_T_eps(ang)
            assert np.allclose(compute_Qbar(Q, ang), T.T @ Q @ T, rtol=1e-12, atol=1e-12)


class TestCLTEdgeCases:
    def test_zero_load_safe(self, v3_laminate: Laminate) -> None:
        res = solve_clt(v3_laminate, np.zeros(3), np.zeros(3))
        assert res.is_zero_load is True
        assert np.all(res.eps0 == 0.0)
        assert np.all(res.kappa == 0.0)
        for layer in res.layers:
            assert np.all(layer.sigma_12_sup == 0.0)
            assert np.all(layer.sigma_12_inf == 0.0)

    def test_asymmetric_laminate_coupling_and_invert_z(self, material_a: Material) -> None:
        lam = Laminate(
            "Asimétrico [0/90]",
            [Ply(0.0, 0.15, material_a), Ply(90.0, 0.15, material_a)],
            symmetric=False,
        )
        res = solve_clt(lam, np.array([100.0, 0.0, 0.0]), np.zeros(3))
        eng = compute_engineering_constants(res.abd)

        assert res.is_asymmetric is True
        assert eng.is_asymmetric is True
        assert "asimétrico" in eng.warning_message.lower()
        assert np.isclose(res.abd.B[0, 0], 1471.96261682243, rtol=1e-6)
        assert np.isclose(res.abd.B[1, 1], -1471.96261682243, rtol=1e-6)
        assert np.isclose(res.eps0[0], 0.0101498767, rtol=1e-4)
        assert np.isclose(res.kappa_m[0], -87.9655979, rtol=1e-4)
        assert np.isclose(eng.with_poisson.Ex, 32841.1215, rtol=1e-4)
        assert not np.isclose(eng.with_poisson.Ex, 75364.5, rtol=1e-2)

        lam_inv = Laminate(
            "Asimétrico invert_z",
            [Ply(0.0, 0.15, material_a), Ply(90.0, 0.15, material_a)],
            symmetric=False,
            invert_z=True,
        )
        res_inv = solve_clt(lam_inv, np.array([100.0, 0.0, 0.0]), np.zeros(3))
        assert np.isclose(res_inv.abd.B[0, 0], -1471.96261682243, rtol=1e-6)
        assert np.isclose(res_inv.kappa_m[0], 87.9655979, rtol=1e-4)

    def test_mixed_load_strain_bc_recovers_v1_reaction(self, v1_laminate: Laminate) -> None:
        mask = [True, False, False, False, False, False]
        vals = [1.4826091026688452e-3, 0.0, 0.0, 0.0, 0.0, 0.0]
        res = solve_clt(
            v1_laminate,
            np.zeros(3),
            np.zeros(3),
            prescribed_strain_mask=mask,
            prescribed_strain_vals=vals,
        )
        assert np.isclose(res.N[0], 100.0, rtol=1e-6)
        assert np.isclose(res.eps0[1], -4.236026007625272e-5, rtol=1e-6)

        # Modo deformación completamente prescrita
        res_all = solve_clt(
            v1_laminate,
            np.zeros(3),
            np.zeros(3),
            prescribed_strain_mask=[True] * 6,
            prescribed_strain_vals=[res.eps0[0], res.eps0[1], 0.0, 0.0, 0.0, 0.0],
        )
        assert np.isclose(res_all.N[0], 100.0, rtol=1e-6)

    def test_offset_shifts_z_and_b_matrix(self, material_a: Material) -> None:
        lam = Laminate("Offset", [Ply(0.0, 0.15, material_a)], symmetric=True, offset=0.5)
        abd = assemble_ABD(lam)
        assert np.isclose(abd.z_mid[0], 0.575, rtol=1e-12)
        assert np.isclose(abd.z_mid[1], 0.425, rtol=1e-12)
        assert abd.is_asymmetric is True

    def test_load_validation_rejects_bad_shapes_or_nan(self, v1_laminate: Laminate) -> None:
        with pytest.raises(ValueError):
            solve_clt(v1_laminate, [100.0, 0.0], [0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            solve_clt(v1_laminate, [float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            LoadCase("Bad", N=(1.0, 2.0, 3.0), prescribed_strain_mask=(False, False))
