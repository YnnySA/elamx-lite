# Implements: specs/clt.md
"""Motor de Teoría Clásica de Laminados (CLT): [Q], [Q̄], [ABD], {ε⁰, κ} y constantes de ingeniería."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .models import Laminate, Material


@dataclass
class LayerABDInfo:
    """Metadatos y matrices constitutivas de cada lámina física en el laminado."""

    ply_index: int
    name: str
    angle: float
    thickness: float
    z_sup: float
    z_mid: float
    z_inf: float
    Q: np.ndarray
    Qbar: np.ndarray
    material: Material


@dataclass
class ABDResult:
    """Resultado del ensamblaje de la matriz de rigidez [ABD]."""

    A: np.ndarray
    B: np.ndarray
    D: np.ndarray
    ABD: np.ndarray
    ABD_inv: np.ndarray | None
    z_mid: np.ndarray
    z_sup: np.ndarray
    z_inf: np.ndarray
    total_thickness: float
    is_asymmetric: bool
    is_singular: bool
    layers: list[LayerABDInfo]


@dataclass
class LayerCLTResult:
    """Deformaciones y tensiones globales (x-y) y locales (1-2) en caras superior e inferior."""

    ply_index: int
    name: str
    angle: float
    thickness: float
    z_sup: float
    z_mid: float
    z_inf: float
    eps_xy_sup: np.ndarray
    eps_xy_inf: np.ndarray
    sigma_xy_sup: np.ndarray
    sigma_xy_inf: np.ndarray
    eps_12_sup: np.ndarray
    eps_12_inf: np.ndarray
    sigma_12_sup: np.ndarray
    sigma_12_inf: np.ndarray


@dataclass
class CLTResult:
    """Resultado completo del análisis CLT directo para una solicitación {N, M}."""

    abd: ABDResult
    N: np.ndarray
    M: np.ndarray
    eps0: np.ndarray
    kappa: np.ndarray
    kappa_m: np.ndarray
    is_zero_load: bool
    is_asymmetric: bool
    layers: list[LayerCLTResult]


@dataclass(frozen=True)
class EngineeringConstantsSet:
    """Conjunto de constantes de ingeniería de membrana y flexión (MPa, -)."""

    Ex: float
    Ey: float
    Gxy: float
    nuxy: float | None
    nuyx: float | None
    Exf: float
    Eyf: float
    Gxyf: float
    nuxyf: float | None
    nuyxf: float | None


@dataclass(frozen=True)
class EngineeringConstants:
    """Constantes de ingeniería efectivas con y sin efecto de Poisson."""

    with_poisson: EngineeringConstantsSet
    without_poisson: EngineeringConstantsSet
    total_thickness: float
    is_asymmetric: bool
    warning_message: str


def compute_Q(mat: Material) -> np.ndarray:
    """Calcula la matriz de rigidez reducida [Q] (3x3, MPa) en ejes locales (1-2)."""
    nu21 = mat.nu21
    denom = 1.0 - mat.nu12 * nu21
    if denom <= 0.0:
        raise ValueError("Matriz constitutiva [Q] inválida: 1 - ν₁₂·ν₂₁ <= 0.")
    q11 = mat.E1 / denom
    q12 = (mat.nu12 * mat.E2) / denom
    q22 = mat.E2 / denom
    q66 = mat.G12
    return np.array(
        [
            [q11, q12, 0.0],
            [q12, q22, 0.0],
            [0.0, 0.0, q66],
        ],
        dtype=float,
    )


def compute_T_eps(angle_deg: float) -> np.ndarray:
    """Matriz de transformación de deformaciones ingenieriles: {ε}_12 = [T_ε] · {ε}_xy."""
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    c2 = c * c
    s2 = s * s
    cs = c * s
    return np.array(
        [
            [c2, s2, cs],
            [s2, c2, -cs],
            [-2.0 * cs, 2.0 * cs, c2 - s2],
        ],
        dtype=float,
    )


def compute_Qbar(Q: np.ndarray, angle_deg: float) -> np.ndarray:
    """Calcula la matriz de rigidez transformada [Q̄] (3x3, MPa) para un ángulo θ en grados."""
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    c2 = c * c
    s2 = s * s
    c3 = c2 * c
    s3 = s2 * s
    c4 = c2 * c2
    s4 = s2 * s2

    q11 = float(Q[0, 0])
    q12 = float(Q[0, 1])
    q22 = float(Q[1, 1])
    q66 = float(Q[2, 2])

    qb11 = q11 * c4 + 2.0 * (q12 + 2.0 * q66) * s2 * c2 + q22 * s4
    qb12 = (q11 + q22 - 4.0 * q66) * s2 * c2 + q12 * (s4 + c4)
    qb22 = q11 * s4 + 2.0 * (q12 + 2.0 * q66) * s2 * c2 + q22 * c4
    qb16 = (q11 - q12 - 2.0 * q66) * s * c3 + (q12 - q22 + 2.0 * q66) * s3 * c
    qb26 = (q11 - q12 - 2.0 * q66) * s3 * c + (q12 - q22 + 2.0 * q66) * s * c3
    qb66 = (q11 + q22 - 2.0 * q12 - 2.0 * q66) * s2 * c2 + q66 * (s4 + c4)

    return np.array(
        [
            [qb11, qb12, qb16],
            [qb12, qb22, qb26],
            [qb16, qb26, qb66],
        ],
        dtype=float,
    )


def assemble_ABD(laminate: Laminate) -> ABDResult:
    """Ensambla las matrices [A], [B], [D], [ABD] y su inversa [ABD]⁻¹."""
    plies = laminate.expanded_plies()
    total_thickness = sum(p.thickness for p in plies)
    if total_thickness <= 0.0:
        raise ValueError("El espesor total del laminado debe ser mayor que cero.")

    A = np.zeros((3, 3), dtype=float)
    B = np.zeros((3, 3), dtype=float)
    D = np.zeros((3, 3), dtype=float)

    n = len(plies)
    z_sup_arr = np.zeros(n, dtype=float)
    z_mid_arr = np.zeros(n, dtype=float)
    z_inf_arr = np.zeros(n, dtype=float)
    layers: list[LayerABDInfo] = []

    z_top = total_thickness / 2.0 + laminate.offset
    for idx, ply in enumerate(plies):
        t_k = ply.thickness
        z_sup = z_top
        z_inf = z_top - t_k
        z_mid = 0.5 * (z_sup + z_inf)

        Q = compute_Q(ply.material)
        Qbar = compute_Qbar(Q, ply.angle)

        A += Qbar * t_k
        B += Qbar * (t_k * z_mid)
        D += Qbar * ((t_k ** 3) / 12.0 + t_k * (z_mid ** 2))

        z_sup_arr[idx] = z_sup
        z_mid_arr[idx] = z_mid
        z_inf_arr[idx] = z_inf

        layer_name = ply.name.strip() if ply.name.strip() else f"Lámina {idx + 1}"
        layers.append(
            LayerABDInfo(
                ply_index=idx + 1,
                name=layer_name,
                angle=ply.angle,
                thickness=t_k,
                z_sup=z_sup,
                z_mid=z_mid,
                z_inf=z_inf,
                Q=Q,
                Qbar=Qbar,
                material=ply.material,
            )
        )
        z_top = z_inf

    ABD = np.block([[A, B], [B, D]])

    tol_B = max(1e-12, 1e-9 * float(np.max(np.abs(A))) * total_thickness)
    is_asymmetric = bool(np.max(np.abs(B)) > tol_B)

    is_singular = False
    ABD_inv: np.ndarray | None = None
    try:
        cond = float(np.linalg.cond(ABD))
        if not math.isfinite(cond) or cond >= 1e14:
            is_singular = True
        else:
            ABD_inv = np.linalg.inv(ABD)
            if not np.all(np.isfinite(ABD_inv)):
                is_singular = True
                ABD_inv = None
    except np.linalg.LinAlgError:
        is_singular = True
        ABD_inv = None

    return ABDResult(
        A=A,
        B=B,
        D=D,
        ABD=ABD,
        ABD_inv=ABD_inv,
        z_mid=z_mid_arr,
        z_sup=z_sup_arr,
        z_inf=z_inf_arr,
        total_thickness=total_thickness,
        is_asymmetric=is_asymmetric,
        is_singular=is_singular,
        layers=layers,
    )


def solve_clt(
    laminate: Laminate,
    N: np.ndarray | Sequence[float],
    M: np.ndarray | Sequence[float],
    prescribed_strain_mask: Sequence[bool] | None = None,
    prescribed_strain_vals: np.ndarray | Sequence[float] | None = None,
) -> CLTResult:
    """Resuelve {ε⁰, κ} y las tensiones/deformaciones por lámina en caras sup e inf."""
    N_arr = np.asarray(N, dtype=float)
    M_arr = np.asarray(M, dtype=float)
    if N_arr.shape != (3,) or M_arr.shape != (3,):
        raise ValueError("Los vectores N y M deben tener dimensión (3,).")
    if not (np.all(np.isfinite(N_arr)) and np.all(np.isfinite(M_arr))):
        raise ValueError("Los vectores de carga N y M deben contener solo valores finitos.")

    if prescribed_strain_mask is None:
        mask = [False] * 6
    else:
        mask = [bool(x) for x in prescribed_strain_mask]
        if len(mask) != 6:
            raise ValueError("prescribed_strain_mask debe tener exactamente 6 elementos.")

    if prescribed_strain_vals is None:
        vals_arr = np.zeros(6, dtype=float)
    else:
        vals_arr = np.asarray(prescribed_strain_vals, dtype=float)
        if vals_arr.shape != (6,) or not np.all(np.isfinite(vals_arr)):
            raise ValueError("prescribed_strain_vals debe tener 6 valores numéricos finitos.")

    abd = assemble_ABD(laminate)
    f_in = np.concatenate([N_arr, M_arr])

    s_indices = [i for i in range(6) if mask[i]]
    l_indices = [i for i in range(6) if not mask[i]]

    if len(s_indices) == 0:
        if abd.is_singular:
            raise ValueError("La matriz [ABD] es singular o está mal condicionada; no se puede resolver.")
        if np.all(N_arr == 0.0) and np.all(M_arr == 0.0):
            sol = np.zeros(6, dtype=float)
            is_zero_load = True
        else:
            sol = np.linalg.solve(abd.ABD, f_in)
            is_zero_load = False
        N_out = N_arr.copy()
        M_out = M_arr.copy()
    elif len(s_indices) == 6:
        sol = vals_arr.copy()
        f_out = abd.ABD @ sol
        N_out = f_out[:3]
        M_out = f_out[3:]
        is_zero_load = bool(np.all(sol == 0.0))
    else:
        ABD_LL = abd.ABD[np.ix_(l_indices, l_indices)]
        ABD_LS = abd.ABD[np.ix_(l_indices, s_indices)]
        try:
            cond_ll = float(np.linalg.cond(ABD_LL))
            if not math.isfinite(cond_ll) or cond_ll >= 1e14:
                raise ValueError("La submatriz [ABD]_LL es singular para las condiciones de contorno mixtas.")
            rhs_L = f_in[l_indices] - ABD_LS @ vals_arr[s_indices]
            x_L = np.linalg.solve(ABD_LL, rhs_L)
        except np.linalg.LinAlgError as exc:
            raise ValueError("No se pudo resolver el sistema mixto [ABD] para las condiciones impuestas.") from exc
        sol = np.zeros(6, dtype=float)
        sol[l_indices] = x_L
        sol[s_indices] = vals_arr[s_indices]
        f_out = abd.ABD @ sol
        N_out = f_out[:3]
        M_out = f_out[3:]
        is_zero_load = bool(np.all(sol == 0.0) and np.all(f_out == 0.0))

    eps0 = sol[:3].copy()
    kappa = sol[3:].copy()
    kappa_m = 1000.0 * kappa

    layer_results: list[LayerCLTResult] = []
    for meta in abd.layers:
        T_eps = compute_T_eps(meta.angle)

        eps_xy_sup = eps0 + meta.z_sup * kappa
        eps_xy_inf = eps0 + meta.z_inf * kappa

        sigma_xy_sup = meta.Qbar @ eps_xy_sup
        sigma_xy_inf = meta.Qbar @ eps_xy_inf

        eps_12_sup = T_eps @ eps_xy_sup
        eps_12_inf = T_eps @ eps_xy_inf

        sigma_12_sup = meta.Q @ eps_12_sup
        sigma_12_inf = meta.Q @ eps_12_inf

        layer_results.append(
            LayerCLTResult(
                ply_index=meta.ply_index,
                name=meta.name,
                angle=meta.angle,
                thickness=meta.thickness,
                z_sup=meta.z_sup,
                z_mid=meta.z_mid,
                z_inf=meta.z_inf,
                eps_xy_sup=eps_xy_sup,
                eps_xy_inf=eps_xy_inf,
                sigma_xy_sup=sigma_xy_sup,
                sigma_xy_inf=sigma_xy_inf,
                eps_12_sup=eps_12_sup,
                eps_12_inf=eps_12_inf,
                sigma_12_sup=sigma_12_sup,
                sigma_12_inf=sigma_12_inf,
            )
        )

    return CLTResult(
        abd=abd,
        N=N_out,
        M=M_out,
        eps0=eps0,
        kappa=kappa,
        kappa_m=kappa_m,
        is_zero_load=is_zero_load,
        is_asymmetric=abd.is_asymmetric,
        layers=layer_results,
    )


def compute_engineering_constants(abd_result: ABDResult) -> EngineeringConstants:
    """Calcula las constantes de ingeniería de membrana y flexión (con y sin Poisson)."""
    if abd_result.is_singular or abd_result.ABD_inv is None:
        raise ValueError("La matriz [ABD] es singular; no es posible calcular las constantes de ingeniería.")

    h = abd_result.total_thickness
    if h <= 0.0:
        raise ValueError("El espesor total del laminado debe ser mayor que cero.")

    a = abd_result.ABD_inv
    A = abd_result.A
    D = abd_result.D

    for idx, label in ((0, "a11"), (1, "a22"), (2, "a66"), (3, "d11"), (4, "d22"), (5, "d66")):
        if a[idx, idx] <= 0.0 or not math.isfinite(float(a[idx, idx])):
            raise ValueError(f"Compliance inválido en [ABD]⁻¹ ({label}={a[idx, idx]}).")

    with_poisson = EngineeringConstantsSet(
        Ex=1.0 / (float(a[0, 0]) * h),
        Ey=1.0 / (float(a[1, 1]) * h),
        Gxy=1.0 / (float(a[2, 2]) * h),
        nuxy=-float(a[0, 1]) / float(a[0, 0]),
        nuyx=-float(a[0, 1]) / float(a[1, 1]),
        Exf=12.0 / (float(a[3, 3]) * (h ** 3)),
        Eyf=12.0 / (float(a[4, 4]) * (h ** 3)),
        Gxyf=12.0 / (float(a[5, 5]) * (h ** 3)),
        nuxyf=-float(a[3, 4]) / float(a[3, 3]),
        nuyxf=-float(a[3, 4]) / float(a[4, 4]),
    )

    without_poisson = EngineeringConstantsSet(
        Ex=float(A[0, 0]) / h,
        Ey=float(A[1, 1]) / h,
        Gxy=float(A[2, 2]) / h,
        nuxy=None,
        nuyx=None,
        Exf=12.0 * float(D[0, 0]) / (h ** 3),
        Eyf=12.0 * float(D[1, 1]) / (h ** 3),
        Gxyf=12.0 * float(D[2, 2]) / (h ** 3),
        nuxyf=None,
        nuyxf=None,
    )

    warning_message = ""
    if abd_result.is_asymmetric:
        warning_message = (
            "Advertencia: el laminado es asimétrico ([B] ≠ 0). Existe acoplamiento "
            "membrana-flexión; las constantes con Poisson se calculan de forma exacta mediante [ABD]⁻¹."
        )

    return EngineeringConstants(
        with_poisson=with_poisson,
        without_poisson=without_poisson,
        total_thickness=h,
        is_asymmetric=abd_result.is_asymmetric,
        warning_message=warning_message,
    )
