"""Invariantes físicos, selección del óptimo y determinismo de la herramienta."""

from __future__ import annotations

import numpy as np
import pytest

from core.clt import assemble_ABD, solve_clt
from core.elamx_io import export_elamx, load_elamx
from core.failure import evaluate_laminate_failure, run_progressive_failure
from core.inverse import InverseDesignConfig, run_inverse_design
from core.models import FailureCriterion, Laminate, Ply
from core.presets import get_design_case, get_material_preset, get_validation_case

pytestmark = pytest.mark.spec


def _inverse_config(case_id: int) -> InverseDesignConfig:
    case = get_design_case(case_id)
    return InverseDesignConfig(
        material=get_material_preset(case.material_name),
        N=case.N,
        M=case.M,
        requirements=case.requirements,
    )


@pytest.mark.parametrize("case_id", (2, 5))
def test_optimal_is_max_r_among_feasible_at_n_min(case_id: int) -> None:
    """§2.3: si hay varios factibles en el primer n, se elige el de mayor R."""
    result = run_inverse_design(_inverse_config(case_id))
    assert result.feasible and result.optimal is not None
    feasible = result.feasible_at_n_min
    assert feasible
    best = max(candidate.r_fpf for candidate in feasible)
    assert result.optimal.r_fpf == pytest.approx(best, rel=1e-12)


def test_load_scaling_halves_reserve_factor() -> None:
    """Linealidad elástica: duplicar {N, M} divide R_FPF por dos."""
    laminate = get_validation_case("V3").laminate
    r1 = evaluate_laminate_failure(solve_clt(laminate, [200, 0, 0], [0, 0, 0]), laminate).r_fpf
    r2 = evaluate_laminate_failure(solve_clt(laminate, [400, 0, 0], [0, 0, 0]), laminate).r_fpf
    assert r2 == pytest.approx(r1 / 2.0, rel=1e-9)


def test_rotation_by_90_swaps_membrane_and_bending_stiffness() -> None:
    """Girar 90° el laminado intercambia A11↔A22 y D11↔D22."""
    material = get_material_preset("A")
    base_plies, symmetric = Laminate.parse_layup_string(
        "[0/90_3]s", material, 0.15, FailureCriterion.TSAI_WU
    )
    base = Laminate("base", base_plies, symmetric=symmetric)
    rotated_plies = [
        Ply(
            angle=(ply.angle + 90.0) % 360.0,
            thickness=ply.thickness,
            material=ply.material,
            criterion=ply.criterion,
        )
        for ply in base_plies
    ]
    rotated = Laminate("rotado", rotated_plies, symmetric=symmetric)
    abd_base = assemble_ABD(base)
    abd_rot = assemble_ABD(rotated)

    assert abd_rot.A[0, 0] == pytest.approx(abd_base.A[1, 1], rel=1e-9)
    assert abd_rot.A[1, 1] == pytest.approx(abd_base.A[0, 0], rel=1e-9)
    assert abd_rot.A[0, 1] == pytest.approx(abd_base.A[0, 1], rel=1e-9)
    assert abd_rot.A[2, 2] == pytest.approx(abd_base.A[2, 2], rel=1e-9)
    assert abd_rot.D[0, 0] == pytest.approx(abd_base.D[1, 1], rel=1e-9)
    assert abd_rot.D[1, 1] == pytest.approx(abd_base.D[0, 0], rel=1e-9)


def test_local_and_global_stress_consistency() -> None:
    """σ_xy = [Q̄]·ε_xy y σ_12 = [Q]·ε_12 en cada cara de cada lámina."""
    case = get_validation_case("V3")
    clt = solve_clt(case.laminate, case.load_case.N, case.load_case.M)
    for layer, meta in zip(clt.layers, clt.abd.layers):
        np.testing.assert_allclose(layer.sigma_xy_sup, meta.Qbar @ layer.eps_xy_sup, rtol=1e-12)
        np.testing.assert_allclose(layer.sigma_xy_inf, meta.Qbar @ layer.eps_xy_inf, rtol=1e-12)
        np.testing.assert_allclose(layer.sigma_12_sup, meta.Q @ layer.eps_12_sup, rtol=1e-12)
        np.testing.assert_allclose(layer.sigma_12_inf, meta.Q @ layer.eps_12_inf, rtol=1e-12)


def test_inverse_design_is_deterministic() -> None:
    first = run_inverse_design(_inverse_config(5))
    second = run_inverse_design(_inverse_config(5))
    assert first.feasible and second.feasible
    assert first.optimal is not None and second.optimal is not None
    assert first.optimal.laminate.compact_notation() == second.optimal.laminate.compact_notation()
    assert first.optimal.n == second.optimal.n
    assert first.optimal.r_fpf == pytest.approx(second.optimal.r_fpf, rel=1e-12)
    assert first.optimal.r_lpf == pytest.approx(second.optimal.r_lpf, rel=1e-12)


def test_progressive_failure_is_deterministic() -> None:
    case = get_validation_case("V3")
    first = run_progressive_failure(
        case.laminate, case.load_case.N, case.load_case.M, d=1e-3
    )
    second = run_progressive_failure(
        case.laminate, case.load_case.N, case.load_case.M, d=1e-3
    )
    signature_first = [
        (step.step, round(step.load_factor, 12), tuple(step.failed_plies), step.mode)
        for step in first.steps
    ]
    signature_second = [
        (step.step, round(step.load_factor, 12), tuple(step.failed_plies), step.mode)
        for step in second.steps
    ]
    assert signature_first == signature_second
    assert first.r_fpf == pytest.approx(second.r_fpf, rel=1e-12)
    assert first.r_lpf == pytest.approx(second.r_lpf, rel=1e-12)


def test_elamx_export_roundtrip_is_stable() -> None:
    case = get_validation_case("V3")
    first = export_elamx([case.laminate.plies[0].material], [case.laminate], [case.load_case])
    second = export_elamx([case.laminate.plies[0].material], [case.laminate], [case.load_case])
    assert "<elamx" in first
    # Los UUID son aleatorios por diseño; se compara el contenido estructural.
    first_data = load_elamx(first)
    second_data = load_elamx(second)
    assert first_data.materials[0].E1 == pytest.approx(second_data.materials[0].E1)
    assert first_data.materials[0].E2 == pytest.approx(second_data.materials[0].E2)
    assert [ply.angle for ply in first_data.laminates[0].expanded_plies()] == [
        ply.angle for ply in second_data.laminates[0].expanded_plies()
    ]
    assert first_data.load_cases[0].N == pytest.approx(second_data.load_cases[0].N)
    assert first_data.load_cases[0].M == pytest.approx(second_data.load_cases[0].M)
