# Implements: specs/failure.md
"""Criterios de falla (Tsai-Wu, Máxima Tensión, Tsai-Hill), factores de reserva y fallo progresivo."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .clt import CLTResult, solve_clt
from .models import FailureCriterion, Laminate, Material, Ply


_TIE_REL_TOL = 1e-7
_TIE_ABS_TOL = 1e-9


@dataclass(frozen=True)
class RFResult:
    """Factor de reserva y modo/submodo de falla en un punto material."""

    rf: float
    mode: str
    submode: str


@dataclass
class PlyFailureResult:
    """Resultado de evaluación de falla por lámina (caras superior e inferior)."""

    ply_index: int
    angle: float
    criterion: FailureCriterion
    rf_sup: float | None
    rf_inf: float | None
    rf: float | None
    critical_face: str | None
    mode: str
    submode: str
    mode_sup: str
    submode_sup: str
    mode_inf: str
    submode_inf: str


@dataclass(frozen=True)
class CriticalPlyInfo:
    """Información de una lámina crítica empatada en el mínimo RF."""

    ply_index: int
    angle: float
    rf: float
    critical_face: str
    mode: str
    submode: str


@dataclass
class LaminateFailureResult:
    """Resultado de primer falla de lámina (FPF) para un laminado."""

    r_fpf: float | None
    ply_results: list[PlyFailureResult]
    critical_plies: list[CriticalPlyInfo]
    has_failure_data: bool


@dataclass
class LPFStep:
    """Paso del análisis de fallo progresivo automático (d = 10⁻³)."""

    step: int
    load_factor: float
    raw_rf: float
    failed_plies: list[int]
    angles: list[float]
    mode: str
    submodes: list[str]
    ply_states_after: list[str]
    clt_result: CLTResult
    ply_rfs: list[float]


@dataclass
class ProgressiveFailureResult:
    """Resultado completo del fallo progresivo automático desde R_FPF hasta R_LPF."""

    r_fpf: float
    r_lpf: float
    ratio_lpf_fpf: float | None
    steps: list[LPFStep]
    terminated_all_matrix_zero_fiber: bool
    terminated_zero_load: bool
    message: str


def _classify_mode(s1: float, s2: float, t12: float, mat: Material) -> tuple[str, str]:
    assert mat.Xt is not None and mat.Xc is not None
    assert mat.Yt is not None and mat.Yc is not None
    assert mat.S is not None

    r1 = (s1 / mat.Xt) if s1 >= 0.0 else ((-s1) / mat.Xc)
    r2 = (s2 / mat.Yt) if s2 >= 0.0 else ((-s2) / mat.Yc)
    r6 = abs(t12) / mat.S

    if max(r1, r2, r6) == 0.0:
        return ("Sin falla", "Sin carga")

    if r1 >= r2 and r1 >= r6:
        return ("fibra", "Fibra Tracción" if s1 >= 0.0 else "Fibra Compresión")
    if r2 >= r6:
        return ("matriz", "Matriz Tracción" if s2 >= 0.0 else "Matriz Compresión")
    return ("matriz", "Matriz Corte")


def evaluate_rf(
    sigma_12: tuple[float, float, float] | np.ndarray,
    mat: Material,
    criterion: FailureCriterion,
) -> RFResult | None:
    """Evalúa el factor de reserva RF y el modo de falla para tensiones locales (σ₁, σ₂, τ₁₂)."""
    if not mat.has_strengths:
        return None

    assert mat.Xt is not None and mat.Xc is not None
    assert mat.Yt is not None and mat.Yc is not None
    assert mat.S is not None

    s1 = float(sigma_12[0])
    s2 = float(sigma_12[1])
    t12 = float(sigma_12[2])

    stress_scale = max(abs(s1), abs(s2), abs(t12))
    if stress_scale <= 1e-15:
        return RFResult(rf=math.inf, mode="Sin falla", submode="Sin carga")

    if criterion == FailureCriterion.MAX_STRESS:
        r1 = (
            (mat.Xt / s1)
            if s1 > 1e-12 * stress_scale
            else ((mat.Xc / (-s1)) if s1 < -1e-12 * stress_scale else math.inf)
        )
        r2 = (
            (mat.Yt / s2)
            if s2 > 1e-12 * stress_scale
            else ((mat.Yc / (-s2)) if s2 < -1e-12 * stress_scale else math.inf)
        )
        r6 = (mat.S / abs(t12)) if abs(t12) > 1e-12 * stress_scale else math.inf

        rf = min(r1, r2, r6)
        if math.isinf(rf):
            return RFResult(rf=math.inf, mode="Sin falla", submode="Sin carga")

        if r1 <= r2 and r1 <= r6:
            return RFResult(rf=rf, mode="fibra", submode="Fibra Tracción" if s1 >= 0.0 else "Fibra Compresión")
        if r2 <= r6:
            return RFResult(rf=rf, mode="matriz", submode="Matriz Tracción" if s2 >= 0.0 else "Matriz Compresión")
        return RFResult(rf=rf, mode="matriz", submode="Matriz Corte")

    if criterion == FailureCriterion.TSAI_HILL:
        x_eff = mat.Xt if s1 > 0.0 else mat.Xc
        y_eff = mat.Yt if s2 > 0.0 else mat.Yc
        q_th = (s1 / x_eff) ** 2 - (s1 * s2) / (x_eff ** 2) + (s2 / y_eff) ** 2 + (t12 / mat.S) ** 2
        rf = (1.0 / math.sqrt(q_th)) if q_th > 0.0 else math.inf
        if math.isinf(rf):
            return RFResult(rf=math.inf, mode="Sin falla", submode="Sin carga")
        mode, submode = _classify_mode(s1, s2, t12, mat)
        return RFResult(rf=rf, mode=mode, submode=submode)

    if criterion == FailureCriterion.TSAI_WU:
        f1 = 1.0 / mat.Xt - 1.0 / mat.Xc
        f2 = 1.0 / mat.Yt - 1.0 / mat.Yc
        f11 = 1.0 / (mat.Xt * mat.Xc)
        f22 = 1.0 / (mat.Yt * mat.Yc)
        f66 = 1.0 / (mat.S ** 2)
        f12 = mat.f12_star * math.sqrt(f11 * f22)

        q_tw = f11 * s1 * s1 + 2.0 * f12 * s1 * s2 + f22 * s2 * s2 + f66 * t12 * t12
        l_tw = f1 * s1 + f2 * s2

        if q_tw == 0.0:
            rf = (1.0 / l_tw) if l_tw > 0.0 else math.inf
        else:
            disc = l_tw * l_tw + 4.0 * q_tw
            if disc < 0.0:
                rf = math.inf
            elif q_tw > 0.0:
                if l_tw >= 0.0:
                    rf = 2.0 / (math.sqrt(disc) + l_tw)
                else:
                    rf = (math.sqrt(disc) - l_tw) / (2.0 * q_tw)
            else:
                rf = (2.0 / (l_tw + math.sqrt(disc))) if l_tw > 0.0 else math.inf

        if math.isinf(rf):
            return RFResult(rf=math.inf, mode="Sin falla", submode="Sin carga")
        mode, submode = _classify_mode(s1, s2, t12, mat)
        return RFResult(rf=rf, mode=mode, submode=submode)

    raise ValueError(f"Criterio de falla no soportado: {criterion!r}.")


def evaluate_laminate_failure(
    clt_result: CLTResult,
    laminate: Laminate,
) -> LaminateFailureResult:
    """Evalúa el factor de reserva en cada lámina y reporta TODAS las láminas críticas empatadas."""
    plies = laminate.expanded_plies()
    if len(plies) != len(clt_result.layers):
        raise ValueError("El número de láminas del resultado CLT no coincide con el laminado.")

    ply_results: list[PlyFailureResult] = []
    valid_plies: list[PlyFailureResult] = []

    for idx, (ply, layer_res) in enumerate(zip(plies, clt_result.layers), start=1):
        res_sup = evaluate_rf(layer_res.sigma_12_sup, ply.material, ply.criterion)
        res_inf = evaluate_rf(layer_res.sigma_12_inf, ply.material, ply.criterion)

        if res_sup is None or res_inf is None:
            ply_results.append(
                PlyFailureResult(
                    ply_index=idx,
                    angle=ply.angle,
                    criterion=ply.criterion,
                    rf_sup=None,
                    rf_inf=None,
                    rf=None,
                    critical_face=None,
                    mode="N/D",
                    submode="Sin resistencias",
                    mode_sup="N/D",
                    submode_sup="Sin resistencias",
                    mode_inf="N/D",
                    submode_inf="Sin resistencias",
                )
            )
            continue

        if res_sup.rf <= res_inf.rf:
            rf_min = res_sup.rf
            crit_face = "sup"
            mode_min = res_sup.mode
            submode_min = res_sup.submode
        else:
            rf_min = res_inf.rf
            crit_face = "inf"
            mode_min = res_inf.mode
            submode_min = res_inf.submode

        item = PlyFailureResult(
            ply_index=idx,
            angle=ply.angle,
            criterion=ply.criterion,
            rf_sup=res_sup.rf,
            rf_inf=res_inf.rf,
            rf=rf_min,
            critical_face=crit_face,
            mode=mode_min,
            submode=submode_min,
            mode_sup=res_sup.mode,
            submode_sup=res_sup.submode,
            mode_inf=res_inf.mode,
            submode_inf=res_inf.submode,
        )
        ply_results.append(item)
        valid_plies.append(item)

    if not valid_plies:
        return LaminateFailureResult(
            r_fpf=None,
            ply_results=ply_results,
            critical_plies=[],
            has_failure_data=False,
        )

    r_fpf = min(p.rf for p in valid_plies if p.rf is not None)
    if math.isinf(r_fpf):
        critical_plies: list[CriticalPlyInfo] = []
    else:
        critical_plies = [
            CriticalPlyInfo(
                ply_index=p.ply_index,
                angle=p.angle,
                rf=p.rf,
                critical_face=p.critical_face or "sup",
                mode=p.mode,
                submode=p.submode,
            )
            for p in valid_plies
            if p.rf is not None and math.isclose(p.rf, r_fpf, rel_tol=_TIE_REL_TOL, abs_tol=_TIE_ABS_TOL)
        ]

    return LaminateFailureResult(
        r_fpf=r_fpf,
        ply_results=ply_results,
        critical_plies=critical_plies,
        has_failure_data=True,
    )


def _evaluate_matrix_failed_fiber_rf(
    sigma_12: tuple[float, float, float] | np.ndarray,
    mat: Material,
) -> RFResult:
    """Evalúa solo falla de fibra (σ₁/Xt o -σ₁/Xc) en láminas ya degradadas por matriz."""
    assert mat.Xt is not None and mat.Xc is not None
    s1 = float(sigma_12[0])
    s2 = float(sigma_12[1])
    t12 = float(sigma_12[2])

    stress_scale = max(abs(s1), abs(s2), abs(t12))
    if stress_scale <= 1e-15 or abs(s1) <= 1e-11 * stress_scale:
        return RFResult(rf=math.inf, mode="Sin falla", submode="Sin carga")

    if s1 > 0.0:
        return RFResult(rf=mat.Xt / s1, mode="fibra", submode="Fibra Tracción")
    return RFResult(rf=mat.Xc / (-s1), mode="fibra", submode="Fibra Compresión")


def _degrade_material(mat: Material, state: str, d: float) -> Material:
    if state == "intact":
        return mat
    if state == "matrix":
        return Material(
            name=mat.name,
            E1=mat.E1,
            E2=mat.E2 * d,
            nu12=0.0,
            G12=mat.G12 * d,
            Xt=mat.Xt,
            Xc=mat.Xc,
            Yt=mat.Yt,
            Yc=mat.Yc,
            S=mat.S,
            f12_star=mat.f12_star,
            default_thickness=mat.default_thickness,
            description=mat.description,
        )
    if state == "fiber":
        return Material(
            name=mat.name,
            E1=mat.E1 * d,
            E2=mat.E2 * d,
            nu12=0.0,
            G12=mat.G12 * d,
            Xt=mat.Xt,
            Xc=mat.Xc,
            Yt=mat.Yt,
            Yc=mat.Yc,
            S=mat.S,
            f12_star=mat.f12_star,
            default_thickness=mat.default_thickness,
            description=mat.description,
        )
    raise ValueError(f"Estado de degradación inválido: '{state}'.")


def run_progressive_failure(
    laminate: Laminate,
    N: np.ndarray | Sequence[float],
    M: np.ndarray | Sequence[float],
    d: float = 1e-3,
    criterion: FailureCriterion | None = None,
    max_steps: int = 200,
) -> ProgressiveFailureResult:
    """Ejecuta fallo progresivo automático (d = 10⁻³) desde R_FPF hasta R_LPF."""
    if isinstance(d, bool) or not (0.0 < float(d) < 1.0):
        raise ValueError("El factor de degradación 'd' debe cumplir 0 < d < 1.")
    d_val = float(d)

    if isinstance(max_steps, bool) or int(max_steps) < 1:
        raise ValueError("'max_steps' debe ser un entero mayor o igual a 1.")
    max_steps_int = int(max_steps)

    N_arr = np.asarray(N, dtype=float)
    M_arr = np.asarray(M, dtype=float)

    base_plies = laminate.expanded_plies()
    if not base_plies:
        raise ValueError("El laminado no tiene láminas para evaluar.")

    for ply in base_plies:
        if not ply.material.has_strengths:
            raise ValueError(
                f"El material '{ply.material.name}' no posee resistencias definidas; "
                "no es posible ejecutar el análisis de fallo progresivo."
            )

    n = len(base_plies)
    ply_states: list[str] = ["intact"] * n
    steps: list[LPFStep] = []
    prev_factor = 0.0

    for step_num in range(1, max_steps_int + 1):
        step_plies = [
            Ply(
                angle=p.angle,
                thickness=p.thickness,
                material=_degrade_material(p.material, ply_states[i], d_val),
                criterion=(criterion if criterion is not None else p.criterion),
                name=p.name,
            )
            for i, p in enumerate(base_plies)
        ]
        step_laminate = Laminate(
            name=laminate.name,
            plies=step_plies,
            symmetric=False,
            with_middle_layer=False,
            offset=laminate.offset,
            invert_z=False,
        )

        clt_res = solve_clt(step_laminate, N_arr, M_arr)

        ply_rfs: list[float] = []
        ply_results_step: list[RFResult] = []
        active_indices: list[int] = []

        for i, (ply, layer_res) in enumerate(zip(step_plies, clt_res.layers)):
            state = ply_states[i]
            if state == "fiber":
                ply_rfs.append(math.inf)
                ply_results_step.append(RFResult(math.inf, "Sin falla", "Ya falló por fibra"))
                continue

            active_indices.append(i)
            if state == "intact":
                res_sup = evaluate_rf(layer_res.sigma_12_sup, ply.material, ply.criterion)
                res_inf = evaluate_rf(layer_res.sigma_12_inf, ply.material, ply.criterion)
                assert res_sup is not None and res_inf is not None
            else:
                res_sup = _evaluate_matrix_failed_fiber_rf(layer_res.sigma_12_sup, ply.material)
                res_inf = _evaluate_matrix_failed_fiber_rf(layer_res.sigma_12_inf, ply.material)

            chosen = res_sup if res_sup.rf <= res_inf.rf else res_inf
            ply_rfs.append(chosen.rf)
            ply_results_step.append(chosen)

        active_rfs = [ply_rfs[i] for i in active_indices]
        min_rf = min(active_rfs) if active_rfs else math.inf

        if math.isinf(min_rf):
            if step_num == 1:
                return ProgressiveFailureResult(
                    r_fpf=math.inf,
                    r_lpf=math.inf,
                    ratio_lpf_fpf=None,
                    steps=[],
                    terminated_all_matrix_zero_fiber=False,
                    terminated_zero_load=True,
                    message="Carga nula ({N} = {M} = 0): no se produce falla en ninguna lámina.",
                )
            return ProgressiveFailureResult(
                r_fpf=steps[0].load_factor,
                r_lpf=math.inf,
                ratio_lpf_fpf=None,
                steps=steps,
                terminated_all_matrix_zero_fiber=True,
                terminated_zero_load=False,
                message=(
                    "Todas las láminas fallaron por matriz y presentan σ₁ ≈ 0 en las fibras; "
                    "no existe falla última de fibra finita (R_LPF = ∞)."
                ),
            )

        load_factor = max(min_rf, prev_factor)
        prev_factor = load_factor

        tied_indices = [
            i
            for i in active_indices
            if math.isclose(ply_rfs[i], min_rf, rel_tol=_TIE_REL_TOL, abs_tol=_TIE_ABS_TOL)
        ]

        modes_in_step: set[str] = set()
        submodes_in_step: list[str] = []
        failed_plies_1based: list[int] = []
        angles_step: list[float] = []

        for idx in tied_indices:
            res_i = ply_results_step[idx]
            mode_i = res_i.mode
            modes_in_step.add(mode_i)
            submodes_in_step.append(res_i.submode)
            failed_plies_1based.append(idx + 1)
            angles_step.append(base_plies[idx].angle)

            if mode_i == "fibra":
                ply_states[idx] = "fiber"
            elif mode_i == "matriz":
                ply_states[idx] = "matrix"

        if modes_in_step == {"fibra"}:
            step_mode = "fibra"
        elif modes_in_step == {"matriz"}:
            step_mode = "matriz"
        else:
            step_mode = "fibra/matriz"

        steps.append(
            LPFStep(
                step=step_num,
                load_factor=load_factor,
                raw_rf=min_rf,
                failed_plies=failed_plies_1based,
                angles=angles_step,
                mode=step_mode,
                submodes=submodes_in_step,
                ply_states_after=list(ply_states),
                clt_result=clt_res,
                ply_rfs=ply_rfs,
            )
        )

        if "fibra" in modes_in_step:
            r_fpf = steps[0].load_factor
            r_lpf = load_factor
            return ProgressiveFailureResult(
                r_fpf=r_fpf,
                r_lpf=r_lpf,
                ratio_lpf_fpf=(r_lpf / r_fpf) if r_fpf > 0.0 and math.isfinite(r_fpf) else None,
                steps=steps,
                terminated_all_matrix_zero_fiber=False,
                terminated_zero_load=False,
                message=(
                    f"Fallo progresivo completado en {step_num} paso(s): "
                    f"R_FPF = {r_fpf:.4f}, R_LPF = {r_lpf:.4f}."
                ),
            )

    r_fpf_val = steps[0].load_factor if steps else math.inf
    return ProgressiveFailureResult(
        r_fpf=r_fpf_val,
        r_lpf=math.inf,
        ratio_lpf_fpf=None,
        steps=steps,
        terminated_all_matrix_zero_fiber=False,
        terminated_zero_load=False,
        message=f"Se alcanzó el máximo de iteraciones ({max_steps_int}) sin falla de fibra.",
    )
