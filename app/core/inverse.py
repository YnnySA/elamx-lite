# Implements: specs/inverse.md
"""Módulo inverso de diseño de laminados (§2.3), 10 campos (§2.4) y análisis (§5)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .clt import (
    CLTResult,
    EngineeringConstants,
    compute_Q,
    compute_Qbar,
    compute_T_eps,
    compute_engineering_constants,
    solve_clt,
)
from .failure import (
    CriticalPlyInfo,
    LPFStep,
    LaminateFailureResult,
    ProgressiveFailureResult,
    evaluate_laminate_failure,
    run_progressive_failure,
)
from .models import DesignRequirements, FailureCriterion, Laminate, Material, Ply


ALLOWED_ANGLES: tuple[float, ...] = (0.0, 45.0, -45.0, 90.0)
SEQUENCE_ORDER: tuple[str, ...] = ("S1", "S2", "S3")
_SEQ_RANK: dict[str, int] = {"S1": 0, "S2": 1, "S3": 2}
_ANGLE_TO_CODE: dict[float, int] = {0.0: 0, 45.0: 1, -45.0: 2, 90.0: 3}
_CODE_TO_ANGLE: tuple[float, ...] = (0.0, 45.0, -45.0, 90.0)


def _validate_finite_float_val(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"'{name}' debe ser un número real finito.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' no puede ser NaN ni infinito.")
    return fval


def _validate_even_int(val: int, name: str, min_val: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"'{name}' debe ser un número entero.")
    ival = int(val)
    if ival < min_val:
        raise ValueError(f"'{name}' debe ser mayor o igual a {min_val} (actual: {ival}).")
    if ival % 2 != 0:
        raise ValueError(f"'{name}' debe ser un entero par (actual: {ival}).")
    return ival


def _validate_vec3(vec: Sequence[float] | np.ndarray, name: str) -> tuple[float, float, float]:
    arr = np.asarray(vec, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"El vector '{name}' debe tener exactamente 3 componentes.")
    items = []
    for idx, val in enumerate(vec if not isinstance(vec, np.ndarray) else vec.tolist()):
        items.append(_validate_finite_float_val(val, f"{name}[{idx}]"))
    return (items[0], items[1], items[2])


@dataclass
class InverseDesignConfig:
    """Configuración del diseño inverso de laminados simétricos (§2.3)."""

    material: Material
    N: tuple[float, float, float] | np.ndarray | Sequence[float] = (0.0, 0.0, 0.0)
    M: tuple[float, float, float] | np.ndarray | Sequence[float] = (0.0, 0.0, 0.0)
    requirements: DesignRequirements = field(default_factory=DesignRequirements)
    n_min: int = 8
    n_max: int = 100
    balanced: bool = True
    max_consecutive: int = 4
    d: float = 1e-3
    criterion: FailureCriterion = FailureCriterion.TSAI_WU
    ply_thickness: float | None = None
    include_analysis: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.material, Material):
            raise ValueError("'material' debe ser una instancia de Material.")
        if not self.material.has_strengths:
            raise ValueError(
                f"El material '{self.material.name}' no tiene resistencias definidas; "
                "el diseño inverso requiere X, X′, Y, Y′ y S."
            )

        self.N = _validate_vec3(self.N, "N")
        self.M = _validate_vec3(self.M, "M")

        if not isinstance(self.requirements, DesignRequirements):
            raise ValueError("'requirements' debe ser una instancia de DesignRequirements.")

        self.n_min = _validate_even_int(self.n_min, "n_min", 8)
        self.n_max = _validate_even_int(self.n_max, "n_max", self.n_min)

        if not isinstance(self.balanced, (bool, np.bool_)):
            raise ValueError("'balanced' debe ser un valor booleano.")
        self.balanced = bool(self.balanced)

        if isinstance(self.max_consecutive, (bool, np.bool_)) or not isinstance(
            self.max_consecutive, (int, np.integer)
        ):
            raise ValueError("'max_consecutive' debe ser un entero positivo.")
        self.max_consecutive = int(self.max_consecutive)
        if self.max_consecutive < 1:
            raise ValueError("'max_consecutive' debe ser mayor o igual a 1.")

        self.d = _validate_finite_float_val(self.d, "d")
        if not (0.0 < self.d < 1.0):
            raise ValueError("El factor de degradación 'd' debe cumplir 0 < d < 1.")

        if isinstance(self.criterion, str) and not isinstance(self.criterion, FailureCriterion):
            self.criterion = FailureCriterion.from_str(self.criterion)
        elif not isinstance(self.criterion, FailureCriterion):
            raise ValueError("'criterion' debe ser una instancia de FailureCriterion.")

        if self.ply_thickness is not None:
            t_val = _validate_finite_float_val(self.ply_thickness, "ply_thickness")
            if t_val <= 0.0:
                raise ValueError("'ply_thickness' debe ser mayor que cero.")
            self.ply_thickness = t_val

        self.include_analysis = bool(self.include_analysis)

    @property
    def effective_ply_thickness(self) -> float:
        return (
            self.ply_thickness
            if self.ply_thickness is not None
            else self.material.default_thickness
        )

    @property
    def N_array(self) -> np.ndarray:
        return np.array(self.N, dtype=float)

    @property
    def M_array(self) -> np.ndarray:
        return np.array(self.M, dtype=float)


@dataclass
class InverseCandidate:
    """Candidato evaluado y materializado con resultados CLT, rigidez y falla."""

    n: int
    total_thickness: float
    half_angles: tuple[float, ...]
    full_angles: tuple[float, ...]
    seq_type: str
    counts: tuple[int, int, int]
    counts_detailed: tuple[int, int, int, int]
    balanced: bool
    max_consecutive: int
    was_redistributed: bool
    original_half_angles: tuple[float, ...] | None
    laminate: Laminate
    clt_result: CLTResult
    eng_constants: EngineeringConstants
    failure_result: LaminateFailureResult
    r_fpf: float
    max_eps0: float
    max_kappa_m: float
    ex_gpa: float
    ey_gpa: float
    gxy_gpa: float
    nuxy: float | None
    exf_gpa: float
    eyf_gpa: float
    gxyf_gpa: float
    nuxyf: float | None
    meets_strength: bool
    meets_stiffness: bool
    meets_consecutive: bool
    is_feasible: bool
    # Se completan solo para el candidato óptimo (fallo progresivo, §2.2).
    r_lpf: float | None = None
    progressive_failure: ProgressiveFailureResult | None = None


@dataclass
class NSearchSummary:
    """Resumen estadístico de la búsqueda para un número total de láminas n."""

    n: int
    evaluated: int
    passed_strength: int
    passed_stiffness: int
    passed_all_before_consec: int
    passed_consecutive: int
    best_r: float | None
    best_notation: str
    failure_reasons: list[str] = field(default_factory=list)

    @property
    def feasible_count(self) -> int:
        return self.passed_consecutive


@dataclass(frozen=True)
class RequirementMargin:
    """Margen de diseño respecto a un requisito específico."""

    name: str
    label: str
    actual_value: float
    limit_value: float
    unit: str
    direction: str
    utilization: float
    margin_pct: float
    satisfied: bool


@dataclass
class GoverningRequirementInfo:
    """Análisis del requisito gobernante (§5.1) y comparación con n - 2."""

    governing_name: str
    governing_label: str
    margins: list[RequirementMargin]
    previous_n_summary: NSearchSummary | None
    summary_text: str


@dataclass
class Mandatory10Fields:
    """Los 10 campos obligatorios de resultado de la Sección 2.4."""

    compact_notation: str
    ply_order_angles: tuple[float, ...]
    num_plies: int
    total_thickness_mm: float
    effective_properties: dict[str, float | None]
    eps0: tuple[float, float, float]
    kappa_m: tuple[float, float, float]
    r_fpf: float
    critical_plies: list[CriticalPlyInfo]
    r_lpf: float
    ratio_lpf_fpf: float | None
    progressive_failure_steps: list[LPFStep]
    progressive_failure: ProgressiveFailureResult


@dataclass
class QuasiIsotropicComparison:
    """Comparación frente al laminado cuasi-isótropo [0/±45/90]_ms más delgado (§5.2)."""

    qi_laminate: Laminate | None
    qi_notation: str
    n_qi: int | None
    h_qi_mm: float | None
    r_fpf_qi: float | None
    r_lpf_qi: float | None
    ex_qi_gpa: float | None
    exf_qi_gpa: float | None
    max_eps0_qi: float | None
    max_kappa_m_qi: float | None
    savings_plies: int | None
    savings_thickness_mm: float | None
    savings_pct: float | None
    feasible_qi: bool
    message: str


@dataclass
class SequenceComparisonEntry:
    """Resultado de una secuencia de Tabla 1 (S1, S2, S3) para un mismo conteo (§5.3)."""

    seq_type: str
    notation: str
    A: np.ndarray
    D: np.ndarray
    ex_gpa: float
    exf_gpa: float
    eps0: np.ndarray
    kappa_m: np.ndarray
    r_fpf: float
    critical_plies: list[CriticalPlyInfo]
    max_consecutive: int
    is_feasible: bool


@dataclass
class UnbalancedComparison:
    """Comparación entre diseño balanceado y sin restricción de balance (§5.5)."""

    balanced_result: InverseDesignResult
    unbalanced_result: InverseDesignResult
    n_balanced: int | None
    n_unbalanced: int | None
    savings_plies: int | None
    A16_balanced: float | None
    A26_balanced: float | None
    A16_unbalanced: float | None
    A26_unbalanced: float | None
    gamma_xy0_balanced: float | None
    gamma_xy0_unbalanced: float | None
    gamma_xy0_uniaxial_balanced: float | None
    gamma_xy0_uniaxial_unbalanced: float | None
    summary_text: str


@dataclass
class InverseDesignResult:
    """Resultado completo del módulo inverso de diseño."""

    feasible: bool
    config: InverseDesignConfig
    optimal: InverseCandidate | None
    mandatory_10_fields: Mandatory10Fields | None
    n_summaries: list[NSearchSummary]
    feasible_at_n_min: list[InverseCandidate]
    redistribution_log: list[str]
    governing_requirement: GoverningRequirementInfo | None
    quasi_isotropic_comparison: QuasiIsotropicComparison | None
    s1_s2_s3_comparison: list[SequenceComparisonEntry]
    message: str

    @property
    def optimal_candidate(self) -> InverseCandidate | None:
        return self.optimal


# ---------------------------------------------------------------------------
# Utilidades de conteo, secuencias y regla de consecutivas
# ---------------------------------------------------------------------------


def min_plies_per_family(n: int) -> int:
    """Mínimo exacto entero ceil(0.10 * n) sin errores de coma flotante."""
    return (n + 9) // 10


def max_consecutive_plies(angles: Sequence[float], tol: float = 1e-9) -> int:
    """Longitud máxima de láminas consecutivas con igual orientación en el laminado."""
    if not angles:
        return 0
    best = 1
    run = 1
    prev = float(angles[0])
    for ang in angles[1:]:
        cur = float(ang)
        if abs(cur - prev) <= tol:
            run += 1
            if run > best:
                best = run
        else:
            run = 1
            prev = cur
    return best


def generate_family_counts(
    n: int,
    balanced: bool = True,
) -> list[tuple[int, int, int, int]]:
    """Genera los conteos del semilaminado (h0, h_+45, h_-45, h90) válidos para n."""
    if n < 8 or n % 2 != 0:
        raise ValueError("'n' debe ser un entero par >= 8.")
    h = n // 2
    min_fam = min_plies_per_family(n)
    h_min = (min_fam + 1) // 2

    counts_list: list[tuple[int, int, int, int]] = []
    for h0 in range(h_min, h - h_min - h_min + 1):
        for h90 in range(h_min, h - h0 - h_min + 1):
            h45 = h - h0 - h90
            if 2 * h45 < min_fam:
                continue
            if balanced:
                if h45 % 2 != 0:
                    continue
                counts_list.append((h0, h45 // 2, h45 // 2, h90))
            else:
                # Ordenar empezando por la partición más cercana al balance
                deltas = sorted(range(h45 + 1), key=lambda hp: (abs(2 * hp - h45), -hp))
                for hp in deltas:
                    hn = h45 - hp
                    counts_list.append((h0, hp, hn, h90))
    return counts_list


def generate_half_sequence(
    counts: tuple[int, int, int, int],
    seq_type: str,
) -> list[float]:
    """Construye el semilaminado (cara externa -> plano medio) según Tabla 1."""
    h0, h_pos45, h_neg45, h90 = counts
    pairs = min(h_pos45, h_neg45)
    b45 = [45.0, -45.0] * pairs + [45.0] * (h_pos45 - pairs) + [-45.0] * (h_neg45 - pairs)
    z0 = [0.0] * h0
    z90 = [90.0] * h90

    if seq_type == "S1":
        return b45 + z0 + z90
    if seq_type == "S2":
        return z0 + b45 + z90
    if seq_type == "S3":
        return z90 + b45 + z0
    raise ValueError(f"Tipo de secuencia desconocido: '{seq_type}'. Use 'S1', 'S2' o 'S3'.")


def _counts_to_codes_half(counts: tuple[int, int, int, int], seq_type: str) -> tuple[int, ...]:
    angles = generate_half_sequence(counts, seq_type)
    return tuple(_ANGLE_TO_CODE[a] for a in angles)


def _format_quick_notation(half_codes: Sequence[int]) -> str:
    """Notación compacta rápida para resúmenes de búsqueda sin construir Ply/Laminate."""
    seq = [_CODE_TO_ANGLE[c] for c in half_codes]
    tokens: list[str] = []
    i = 0
    m = len(seq)
    sub_map = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    while i < m:
        if i + 1 < m and seq[i] == 45.0 and seq[i + 1] == -45.0:
            pairs = 1
            j = i + 2
            while j + 1 < m and seq[j] == 45.0 and seq[j + 1] == -45.0:
                pairs += 1
                j += 2
            tokens.append("±45" if pairs == 1 else f"(±45){str(pairs).translate(sub_map)}")
            i = j
            continue
        cnt = 1
        j = i + 1
        while j < m and seq[j] == seq[i]:
            cnt += 1
            j += 1
        ang_s = str(int(seq[i]))
        tokens.append(ang_s if cnt == 1 else f"{ang_s}{str(cnt).translate(sub_map)}")
        i = j
    return "[" + "/".join(tokens) + "]s"


# ---------------------------------------------------------------------------
# Evaluador vectorizado de búsqueda rápida (4 orientaciones fijas)
# ---------------------------------------------------------------------------


@dataclass
class _FastEvalOutcome:
    half_codes: tuple[int, ...]
    counts_half: tuple[int, int, int, int]
    seq_type: str
    r_fpf: float
    max_eps0: float
    max_kappa_m: float
    ex_gpa: float
    exf_gpa: float
    max_consec: int
    meets_strength: bool
    meets_stiffness: bool
    meets_consecutive: bool
    stiffness_reasons: tuple[str, ...]

    @property
    def is_feasible_raw(self) -> bool:
        return self.meets_strength and self.meets_stiffness


class _FastEvaluator:
    """Precalcula [Q], [Q̄] y [T_ε] para {0, +45, -45, 90} acelerando la búsqueda."""

    def __init__(self, config: InverseDesignConfig) -> None:
        self.config = config
        self.mat = config.material
        self.t = config.effective_ply_thickness
        self.N = config.N_array
        self.M = config.M_array
        self.is_zero_N = bool(np.all(self.N == 0.0))
        self.is_zero_M = bool(np.all(self.M == 0.0))
        self.is_zero_load = self.is_zero_N and self.is_zero_M
        self.req = config.requirements
        self.criterion = config.criterion

        self.Q = compute_Q(self.mat)
        self.Qbar = np.stack([compute_Qbar(self.Q, a) for a in _CODE_TO_ANGLE], axis=0)
        self.Teps = np.stack([compute_T_eps(a) for a in _CODE_TO_ANGLE], axis=0)
        self.QT = np.einsum("ij,cjk->cik", self.Q, self.Teps)

        assert (
            self.mat.Xt is not None
            and self.mat.Xc is not None
            and self.mat.Yt is not None
            and self.mat.Yc is not None
            and self.mat.S is not None
        )
        self.Xt = float(self.mat.Xt)
        self.Xc = float(self.mat.Xc)
        self.Yt = float(self.mat.Yt)
        self.Yc = float(self.mat.Yc)
        self.S = float(self.mat.S)

        self.f1 = 1.0 / self.Xt - 1.0 / self.Xc
        self.f2 = 1.0 / self.Yt - 1.0 / self.Yc
        self.f11 = 1.0 / (self.Xt * self.Xc)
        self.f22 = 1.0 / (self.Yt * self.Yc)
        self.f66 = 1.0 / (self.S * self.S)
        self.f12 = float(self.mat.f12_star) * math.sqrt(self.f11 * self.f22)

        self._n_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_z_arrays(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._n_cache.get(n)
        if cached is not None:
            return cached
        h = n // 2
        t = self.t
        z_mid_half = (h - np.arange(h, dtype=float) - 0.5) * t
        w_half = 2.0 * ((t ** 3) / 12.0 + t * (z_mid_half ** 2))
        z_sup_full = (0.5 * n - np.arange(n, dtype=float)) * t
        z_inf_full = z_sup_full - t
        res = (w_half, z_sup_full, z_inf_full)
        self._n_cache[n] = res
        return res

    def _rf_batch(self, sigma_12: np.ndarray) -> float:
        """Vectorized exact replica of failure.evaluate_rf min(RF)."""
        s1 = sigma_12[:, 0]
        s2 = sigma_12[:, 1]
        t12 = sigma_12[:, 2]
        scale = np.maximum(np.maximum(np.abs(s1), np.abs(s2)), np.abs(t12))
        active = scale > 1e-15
        if not np.any(active):
            return math.inf

        s1a = s1[active]
        s2a = s2[active]
        t12a = t12[active]
        sca = scale[active]

        if self.criterion == FailureCriterion.TSAI_WU:
            q_tw = (
                self.f11 * s1a * s1a
                + 2.0 * self.f12 * s1a * s2a
                + self.f22 * s2a * s2a
                + self.f66 * t12a * t12a
            )
            l_tw = self.f1 * s1a + self.f2 * s2a
            rfs = np.full(s1a.shape, math.inf, dtype=float)

            zero_q = q_tw == 0.0
            pos_l = l_tw > 0.0
            mask_zq_pl = zero_q & pos_l
            if np.any(mask_zq_pl):
                rfs[mask_zq_pl] = 1.0 / l_tw[mask_zq_pl]

            nz_q = ~zero_q
            if np.any(nz_q):
                disc = l_tw[nz_q] ** 2 + 4.0 * q_tw[nz_q]
                valid_disc = disc >= 0.0
                if np.any(valid_disc):
                    idx_nz = np.flatnonzero(nz_q)[valid_disc]
                    d_v = disc[valid_disc]
                    sqrt_d = np.sqrt(d_v)
                    q_v = q_tw[idx_nz]
                    l_v = l_tw[idx_nz]

                    rf_v = np.full(q_v.shape, math.inf, dtype=float)
                    pos_q = q_v > 0.0
                    pos_q_pos_l = pos_q & (l_v >= 0.0)
                    pos_q_neg_l = pos_q & (l_v < 0.0)
                    neg_q_pos_l = (~pos_q) & (l_v > 0.0)

                    rf_v[pos_q_pos_l] = 2.0 / (sqrt_d[pos_q_pos_l] + l_v[pos_q_pos_l])
                    rf_v[pos_q_neg_l] = (sqrt_d[pos_q_neg_l] - l_v[pos_q_neg_l]) / (
                        2.0 * q_v[pos_q_neg_l]
                    )
                    rf_v[neg_q_pos_l] = 2.0 / (l_v[neg_q_pos_l] + sqrt_d[neg_q_pos_l])
                    rfs[idx_nz] = rf_v
            return float(np.min(rfs))

        if self.criterion == FailureCriterion.MAX_STRESS:
            thr = 1e-12 * sca
            r1 = np.where(
                s1a > thr,
                self.Xt / np.where(s1a > thr, s1a, 1.0),
                np.where(s1a < -thr, self.Xc / np.where(s1a < -thr, -s1a, 1.0), math.inf),
            )
            r2 = np.where(
                s2a > thr,
                self.Yt / np.where(s2a > thr, s2a, 1.0),
                np.where(s2a < -thr, self.Yc / np.where(s2a < -thr, -s2a, 1.0), math.inf),
            )
            at12 = np.abs(t12a)
            r6 = np.where(at12 > thr, self.S / np.where(at12 > thr, at12, 1.0), math.inf)
            return float(np.min(np.minimum(np.minimum(r1, r2), r6)))

        if self.criterion == FailureCriterion.TSAI_HILL:
            x_eff = np.where(s1a > 0.0, self.Xt, self.Xc)
            y_eff = np.where(s2a > 0.0, self.Yt, self.Yc)
            q_th = (
                (s1a / x_eff) ** 2
                - (s1a * s2a) / (x_eff ** 2)
                + (s2a / y_eff) ** 2
                + (t12a / self.S) ** 2
            )
            pos = q_th > 0.0
            if not np.any(pos):
                return math.inf
            return float(1.0 / math.sqrt(float(np.max(q_th[pos]))))

        raise ValueError(f"Criterio no soportado: {self.criterion!r}.")

    def eval_membrane_props(
        self,
        n: int,
        counts_half: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, float, float, bool]:
        """Calcula eps0, ex_gpa, max_eps0 y si cumple rigidez de membrana."""
        h0, hp, hn, h90 = counts_half
        h_tot = n * self.t
        A = (2.0 * self.t) * (
            h0 * self.Qbar[0]
            + hp * self.Qbar[1]
            + hn * self.Qbar[2]
            + h90 * self.Qbar[3]
        )
        a_inv = np.linalg.inv(A)
        ex_gpa = (1.0 / (float(a_inv[0, 0]) * h_tot)) / 1000.0
        eps0 = np.zeros(3, dtype=float) if self.is_zero_N else (a_inv @ self.N)
        max_eps0 = float(np.max(np.abs(eps0)))

        ok_mem = True
        if self.req.max_eps0 is not None and max_eps0 > self.req.max_eps0 + 1e-12:
            ok_mem = False
        if self.req.min_ex_gpa is not None and ex_gpa + 1e-12 < self.req.min_ex_gpa:
            ok_mem = False
        return eps0, ex_gpa, max_eps0, ok_mem

    def eval_sequence(
        self,
        n: int,
        counts_half: tuple[int, int, int, int],
        half_codes: tuple[int, ...],
        seq_type: str,
        eps0: np.ndarray,
        ex_gpa: float,
        max_eps0: float,
    ) -> _FastEvalOutcome:
        h_tot = n * self.t
        w_half, z_sup_full, z_inf_full = self._get_z_arrays(n)
        idx_arr = np.asarray(half_codes, dtype=np.intp)
        D = np.tensordot(w_half, self.Qbar[idx_arr], axes=(0, 0))
        d_inv = np.linalg.inv(D)
        exf_gpa = (12.0 / (float(d_inv[0, 0]) * (h_tot ** 3))) / 1000.0

        kappa = np.zeros(3, dtype=float) if self.is_zero_M else (d_inv @ self.M)
        kappa_m = 1000.0 * kappa
        max_kappa_m = float(np.max(np.abs(kappa_m)))

        if self.is_zero_load:
            r_fpf = math.inf
        elif self.is_zero_M:
            unique_codes = list(dict.fromkeys(half_codes))
            u_arr = np.asarray(unique_codes, dtype=np.intp)
            sigma_unique = self.QT[u_arr] @ eps0
            r_fpf = self._rf_batch(sigma_unique)
        else:
            full_codes = half_codes + half_codes[::-1]
            full_arr = np.asarray(full_codes, dtype=np.intp)
            qt_full = self.QT[full_arr]
            s_e0 = qt_full @ eps0
            s_ek = qt_full @ kappa
            s_sup = s_e0 + z_sup_full[:, None] * s_ek
            s_inf = s_e0 + z_inf_full[:, None] * s_ek
            sigma_all = np.vstack((s_sup, s_inf))
            r_fpf = self._rf_batch(sigma_all)

        full_codes_tuple = half_codes + half_codes[::-1]
        max_consec = _max_consec_codes(full_codes_tuple)

        meets_strength = r_fpf >= self.req.r_min - 1e-12
        reasons: list[str] = []
        if not meets_strength:
            reasons.append("resistencia")

        meets_stiffness = True
        if self.req.max_eps0 is not None and max_eps0 > self.req.max_eps0 + 1e-12:
            meets_stiffness = False
            reasons.append("máx |ε⁰|")
        if self.req.max_kappa_m is not None and max_kappa_m > self.req.max_kappa_m + 1e-12:
            meets_stiffness = False
            reasons.append("máx |κ|")
        if self.req.min_ex_gpa is not None and ex_gpa + 1e-12 < self.req.min_ex_gpa:
            meets_stiffness = False
            reasons.append("Ex")
        if self.req.min_exf_gpa is not None and exf_gpa + 1e-12 < self.req.min_exf_gpa:
            meets_stiffness = False
            reasons.append("Exf")

        meets_consec = max_consec <= self.config.max_consecutive

        return _FastEvalOutcome(
            half_codes=half_codes,
            counts_half=counts_half,
            seq_type=seq_type,
            r_fpf=r_fpf,
            max_eps0=max_eps0,
            max_kappa_m=max_kappa_m,
            ex_gpa=ex_gpa,
            exf_gpa=exf_gpa,
            max_consec=max_consec,
            meets_strength=meets_strength,
            meets_stiffness=meets_stiffness,
            meets_consecutive=meets_consec,
            stiffness_reasons=tuple(reasons),
        )


def _max_consec_codes(codes: Sequence[int]) -> int:
    if not codes:
        return 0
    best = 1
    run = 1
    prev = codes[0]
    for c in codes[1:]:
        if c == prev:
            run += 1
            if run > best:
                best = run
        else:
            run = 1
            prev = c
    return best


def _rank_key(c: _FastEvalOutcome) -> tuple[int, float, int, int, int, int, int]:
    """Clave de ordenación determinista (mayor R primero, segura ante R = inf)."""
    r = c.r_fpf
    inf_flag = 0 if math.isinf(r) else 1
    r_term = 0.0 if math.isinf(r) else -round(r, 9)
    n45 = c.counts_half[1] + c.counts_half[2]
    n0 = c.counts_half[0]
    return (
        inf_flag,
        r_term,
        0 if c.meets_consecutive else 1,
        _SEQ_RANK.get(c.seq_type, 9),
        c.max_consec,
        -n45,
        -n0,
    )


# ---------------------------------------------------------------------------
# Paso 5: Redistribución por consecutivas > max_consecutive
# ---------------------------------------------------------------------------


def _keeps_45_pairs(codes: Sequence[int], balanced: bool) -> bool:
    if not balanced:
        return True
    i = 0
    m = len(codes)
    while i < m:
        if codes[i] in (1, 2):
            if i + 1 >= m:
                return False
            if (codes[i], codes[i + 1]) != (1, 2):
                return False
            i += 2
        else:
            i += 1
    return True


def _is_valid_half_codes(half_codes: Sequence[int], max_consec: int) -> bool:
    if not half_codes:
        return False
    max_tail = max_consec // 2
    if max_tail < 1:
        return False
    # Interior runs <= max_consec
    run = 1
    for i in range(1, len(half_codes)):
        if half_codes[i] == half_codes[i - 1]:
            run += 1
            if run > max_consec:
                return False
        else:
            run = 1
    # Tail run <= max_consec // 2 (reflected across midplane)
    tail_val = half_codes[-1]
    tail_len = 0
    for val in reversed(half_codes):
        if val == tail_val:
            tail_len += 1
        else:
            break
    return tail_len <= max_tail


def _constructive_interleavings(
    counts_half: tuple[int, int, int, int],
    max_consec: int,
    pair_units: bool = False,
) -> list[tuple[int, ...]]:
    """Genera intercalaciones constructivas válidas (largest-remainder-first)."""
    h0, hp, hn, h90 = counts_half
    max_tail = max_consec // 2
    if max_tail < 1:
        return []

    if pair_units:
        pairs = min(hp, hn)
        rem_p = hp - pairs
        rem_n = hn - pairs
        # Unidad 4 representa el par (1, 2) = (+45, -45)
        unit_counts = {0: h0, 4: pairs, 1: rem_p, 2: rem_n, 3: h90}
        unit_len = {0: 1, 1: 1, 2: 1, 3: 1, 4: 2}
    else:
        unit_counts = {0: h0, 1: hp, 2: hn, 3: h90}
        unit_len = {0: 1, 1: 1, 2: 1, 3: 1}

    total_units = sum(unit_counts.values())
    results: list[tuple[int, ...]] = []
    # Probar distintos órdenes iniciales de desempate
    tie_orders = [
        (4, 0, 1, 2, 3),
        (0, 4, 1, 2, 3),
        (3, 4, 0, 1, 2),
        (1, 2, 0, 3, 4),
    ]
    for tie_pref in tie_orders:
        rem = dict(unit_counts)
        seq_units: list[int] = []
        ok = True
        for _ in range(total_units):
            # Expand current codes to test run limits
            cur_codes: list[int] = []
            for u in seq_units:
                if u == 4:
                    cur_codes.extend((1, 2))
                else:
                    cur_codes.append(u)

            last_code = cur_codes[-1] if cur_codes else None
            cur_run = 0
            if last_code is not None:
                for c in reversed(cur_codes):
                    if c == last_code:
                        cur_run += 1
                    else:
                        break

            avail = [u for u, cnt in rem.items() if cnt > 0]
            if not avail:
                ok = False
                break

            # Filtrar unidades que no violan max_consec
            feasible_u: list[int] = []
            for u in avail:
                u_first = 1 if u == 4 else u
                if last_code is not None and u_first == last_code and cur_run + 1 > max_consec:
                    continue
                # Verificar también si es la última unidad para la cola
                rem_after = sum(rem.values()) - 1
                if rem_after == 0:
                    u_last = 2 if u == 4 else u
                    tail_add = 1
                    if u == 4:
                        tail_len = 1
                    else:
                        tail_len = (cur_run + tail_add) if u == last_code else 1
                    if tail_len > max_tail:
                        continue
                feasible_u.append(u)

            if not feasible_u:
                ok = False
                break

            # Elegir la unidad de mayor conteo restante (diferente de la última si es posible cuando cur_run >= 1)
            feasible_u.sort(
                key=lambda u: (
                    -rem[u] * unit_len[u],
                    1 if (last_code is not None and (1 if u == 4 else u) == last_code) else 0,
                    tie_pref.index(u),
                )
            )
            chosen = feasible_u[0]
            seq_units.append(chosen)
            rem[chosen] -= 1

        if ok:
            expanded: list[int] = []
            for u in seq_units:
                if u == 4:
                    expanded.extend((1, 2))
                else:
                    expanded.append(u)
            t_exp = tuple(expanded)
            if _is_valid_half_codes(t_exp, max_consec):
                results.append(t_exp)
    return results


def _generate_valid_permutations(
    orig_codes: tuple[int, ...],
    counts_half: tuple[int, int, int, int],
    max_consec: int,
    balanced: bool,
) -> list[tuple[int, ...]]:
    """Genera permutaciones válidas (<= max_consec a través del plano medio) para Paso 5."""
    max_tail = max_consec // 2
    if max_tail < 1:
        return []

    seen: set[tuple[int, ...]] = set()
    candidates: list[tuple[int, ...]] = []

    def _add_if_valid(seq: tuple[int, ...]) -> None:
        if seq not in seen and _is_valid_half_codes(seq, max_consec):
            seen.add(seq)
            candidates.append(seq)

    h = len(orig_codes)
    # 1. Reubicaciones e intercambios simples de 1 lámina
    orig_list = list(orig_codes)
    for i in range(h):
        item = orig_list[i]
        base = orig_list[:i] + orig_list[i + 1 :]
        for j in range(h):
            if j == i:
                continue
            cand = tuple(base[:j] + [item] + base[j:])
            _add_if_valid(cand)
        for j in range(i + 1, h):
            if orig_list[i] == orig_list[j]:
                continue
            swapped = list(orig_list)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            _add_if_valid(tuple(swapped))

    # 2. Reubicaciones de pares (+45, -45) si existen
    i = 0
    while i + 1 < h:
        if orig_list[i] == 1 and orig_list[i + 1] == 2:
            pair = [1, 2]
            base = orig_list[:i] + orig_list[i + 2 :]
            for j in range(len(base) + 1):
                _add_if_valid(tuple(base[:j] + pair + base[j:]))
            i += 2
        else:
            i += 1

    # 3. Intercalaciones constructivas (con pares y sin pares)
    for seq in _constructive_interleavings(counts_half, max_consec, pair_units=True):
        _add_if_valid(seq)
    for seq in _constructive_interleavings(counts_half, max_consec, pair_units=False):
        _add_if_valid(seq)

    # 4. Backtracking acotado con poda temprana (primero preservando pares ±45 si balanced)
    h0, hp, hn, h90 = counts_half
    if balanced and hp == hn and hp > 0:
        # Pares (4 = [1,2]) + 0 + 90
        pair_rem = {0: h0, 3: h90, 4: hp}
        _backtrack_valid_units(
            pair_rem,
            total_len=h,
            max_consec=max_consec,
            max_tail=max_tail,
            limit=300,
            add_fn=_add_if_valid,
            pair_mode=True,
        )

    # Backtracking general sobre láminas individuales (cubre casos tipo Caso 7 o n grandes)
    ply_rem = {0: h0, 1: hp, 2: hn, 3: h90}
    _backtrack_valid_units(
        ply_rem,
        total_len=h,
        max_consec=max_consec,
        max_tail=max_tail,
        limit=500,
        add_fn=_add_if_valid,
        pair_mode=False,
    )

    return candidates


def _backtrack_valid_units(
    rem_init: dict[int, int],
    total_len: int,
    max_consec: int,
    max_tail: int,
    limit: int,
    add_fn,
    pair_mode: bool,
) -> None:
    rem = dict(rem_init)
    buf: list[int] = []
    collected = 0
    order = tuple(k for k, v in rem_init.items() if v > 0)

    def _dfs(last_code: int, run_len: int) -> None:
        nonlocal collected
        if collected >= limit:
            return
        cur_len = len(buf)
        if cur_len == total_len:
            if run_len <= max_tail:
                add_fn(tuple(buf))
                collected += 1
            return

        for u in order:
            if rem[u] <= 0:
                continue
            if pair_mode and u == 4:
                # Añade (1, 2): nunca excede run_len=1 si last_code != 1, o run_len+1 <= max_consec si last_code == 1
                new_run_1 = (run_len + 1) if last_code == 1 else 1
                if new_run_1 > max_consec:
                    continue
                rem[u] -= 1
                buf.append(1)
                buf.append(2)
                _dfs(2, 1)
                buf.pop()
                buf.pop()
                rem[u] += 1
            else:
                new_run = (run_len + 1) if u == last_code else 1
                if new_run > max_consec:
                    continue
                rem[u] -= 1
                buf.append(u)
                _dfs(u, new_run)
                buf.pop()
                rem[u] += 1
            if collected >= limit:
                return

    _dfs(-1, 0)


def _redistribute_candidate(
    cand: _FastEvalOutcome,
    evaluator: _FastEvaluator,
    eps0: np.ndarray,
    ex_gpa: float,
    max_eps0: float,
) -> _FastEvalOutcome | None:
    """Ejecuta Paso 5 sobre un candidato factible que excede max_consecutive."""
    n = 2 * len(cand.half_codes)
    perms = _generate_valid_permutations(
        cand.half_codes,
        cand.counts_half,
        evaluator.config.max_consecutive,
        evaluator.config.balanced,
    )
    valid_outcomes: list[_FastEvalOutcome] = []
    for half_codes in perms:
        out = evaluator.eval_sequence(
            n=n,
            counts_half=cand.counts_half,
            half_codes=half_codes,
            seq_type=f"{cand.seq_type} (redistribuido)",
            eps0=eps0,
            ex_gpa=ex_gpa,
            max_eps0=max_eps0,
        )
        if out.meets_strength and out.meets_stiffness and out.meets_consecutive:
            valid_outcomes.append(out)

    if not valid_outcomes:
        return None

    orig = cand.half_codes

    def _redist_key(o: _FastEvalOutcome) -> tuple[int, float, int, int, tuple[int, ...]]:
        r = o.r_fpf
        inf_flag = 0 if math.isinf(r) else 1
        r_term = 0.0 if math.isinf(r) else -round(r, 9)
        pair_pen = 0 if _keeps_45_pairs(o.half_codes, evaluator.config.balanced) else 1
        diff = sum(1 for a, b in zip(orig, o.half_codes) if a != b)
        return (inf_flag, r_term, pair_pen, diff, o.half_codes)

    valid_outcomes.sort(key=_redist_key)
    return valid_outcomes[0]


# ---------------------------------------------------------------------------
# Materialización canónica con motor M1 (clt.py + failure.py)
# ---------------------------------------------------------------------------


def _materialize_candidate(
    half_codes: tuple[int, ...],
    seq_type: str,
    config: InverseDesignConfig,
    was_redistributed: bool = False,
    original_half_codes: tuple[int, ...] | None = None,
    name: str | None = None,
) -> InverseCandidate:
    t = config.effective_ply_thickness
    half_angles = tuple(_CODE_TO_ANGLE[c] for c in half_codes)
    full_angles = half_angles + half_angles[::-1]
    n = len(full_angles)

    plies = [
        Ply(
            angle=ang,
            thickness=t,
            material=config.material,
            criterion=config.criterion,
        )
        for ang in half_angles
    ]
    lam_name = name or f"Diseño óptimo ({seq_type})"
    laminate = Laminate(
        name=lam_name,
        plies=plies,
        symmetric=True,
        with_middle_layer=False,
    )
    clt_res = solve_clt(laminate, config.N_array, config.M_array)
    eng = compute_engineering_constants(clt_res.abd)
    fail_res = evaluate_laminate_failure(clt_res, laminate)
    assert fail_res.r_fpf is not None

    r_fpf = float(fail_res.r_fpf)
    max_eps0 = float(np.max(np.abs(clt_res.eps0)))
    max_kappa_m = float(np.max(np.abs(clt_res.kappa_m)))

    wp = eng.with_poisson
    ex_gpa = wp.Ex / 1000.0
    ey_gpa = wp.Ey / 1000.0
    gxy_gpa = wp.Gxy / 1000.0
    exf_gpa = wp.Exf / 1000.0
    eyf_gpa = wp.Eyf / 1000.0
    gxyf_gpa = wp.Gxyf / 1000.0

    n0 = sum(1 for a in full_angles if a == 0.0)
    np45 = sum(1 for a in full_angles if a == 45.0)
    nn45 = sum(1 for a in full_angles if a == -45.0)
    n90 = sum(1 for a in full_angles if a == 90.0)
    max_consec = max_consecutive_plies(full_angles)

    req = config.requirements
    meets_strength = r_fpf >= req.r_min - 1e-12
    meets_stiffness = True
    if req.max_eps0 is not None and max_eps0 > req.max_eps0 + 1e-12:
        meets_stiffness = False
    if req.max_kappa_m is not None and max_kappa_m > req.max_kappa_m + 1e-12:
        meets_stiffness = False
    if req.min_ex_gpa is not None and ex_gpa + 1e-12 < req.min_ex_gpa:
        meets_stiffness = False
    if req.min_exf_gpa is not None and exf_gpa + 1e-12 < req.min_exf_gpa:
        meets_stiffness = False
    meets_consec = max_consec <= config.max_consecutive

    orig_half_angles = (
        tuple(_CODE_TO_ANGLE[c] for c in original_half_codes)
        if original_half_codes is not None
        else None
    )

    return InverseCandidate(
        n=n,
        total_thickness=laminate.total_thickness,
        half_angles=half_angles,
        full_angles=full_angles,
        seq_type=seq_type,
        counts=(n0, np45 + nn45, n90),
        counts_detailed=(n0, np45, nn45, n90),
        balanced=(np45 == nn45),
        max_consecutive=max_consec,
        was_redistributed=was_redistributed,
        original_half_angles=orig_half_angles,
        laminate=laminate,
        clt_result=clt_res,
        eng_constants=eng,
        failure_result=fail_res,
        r_fpf=r_fpf,
        max_eps0=max_eps0,
        max_kappa_m=max_kappa_m,
        ex_gpa=ex_gpa,
        ey_gpa=ey_gpa,
        gxy_gpa=gxy_gpa,
        nuxy=wp.nuxy,
        exf_gpa=exf_gpa,
        eyf_gpa=eyf_gpa,
        gxyf_gpa=gxyf_gpa,
        nuxyf=wp.nuxyf,
        meets_strength=meets_strength,
        meets_stiffness=meets_stiffness,
        meets_consecutive=meets_consec,
        is_feasible=meets_strength and meets_stiffness and meets_consec,
    )


# ---------------------------------------------------------------------------
# Funciones de reporte §2.4 y análisis §5
# ---------------------------------------------------------------------------


def build_mandatory_10_fields(
    candidate: InverseCandidate,
    N: np.ndarray | Sequence[float],
    M: np.ndarray | Sequence[float],
    d: float = 1e-3,
    criterion: FailureCriterion = FailureCriterion.TSAI_WU,
) -> Mandatory10Fields:
    """Construye los 10 campos obligatorios de resultado de la Sección 2.4."""
    prog = run_progressive_failure(
        candidate.laminate,
        np.asarray(N, dtype=float),
        np.asarray(M, dtype=float),
        d=d,
        criterion=criterion,
    )
    wp = candidate.eng_constants.with_poisson
    eff_props: dict[str, float | None] = {
        "Ex": wp.Ex / 1000.0,
        "Ey": wp.Ey / 1000.0,
        "Gxy": wp.Gxy / 1000.0,
        "nuxy": wp.nuxy,
        "Exf": wp.Exf / 1000.0,
        "Eyf": wp.Eyf / 1000.0,
        "Gxyf": wp.Gxyf / 1000.0,
        "nuxyf": wp.nuxyf,
    }
    eps0 = tuple(float(x) for x in candidate.clt_result.eps0)
    kappa_m = tuple(float(x) for x in candidate.clt_result.kappa_m)
    assert len(eps0) == 3 and len(kappa_m) == 3

    return Mandatory10Fields(
        compact_notation=candidate.laminate.compact_notation(),
        ply_order_angles=candidate.full_angles,
        num_plies=candidate.n,
        total_thickness_mm=candidate.total_thickness,
        effective_properties=eff_props,
        eps0=eps0,  # type: ignore[arg-type]
        kappa_m=kappa_m,  # type: ignore[arg-type]
        r_fpf=candidate.r_fpf,
        critical_plies=list(candidate.failure_result.critical_plies),
        r_lpf=prog.r_lpf,
        ratio_lpf_fpf=prog.ratio_lpf_fpf,
        progressive_failure_steps=list(prog.steps),
        progressive_failure=prog,
    )


def analyze_governing_requirement(
    candidate: InverseCandidate,
    requirements: DesignRequirements,
    previous_n_summary: NSearchSummary | None = None,
) -> GoverningRequirementInfo:
    """Identifica el requisito gobernante (§5.1) y los márgenes de diseño."""
    margins: list[RequirementMargin] = []

    # 1. Resistencia R >= r_min
    r_actual = candidate.r_fpf
    r_limit = requirements.r_min
    if math.isinf(r_actual):
        r_util = 0.0
        r_margin = math.inf
    else:
        r_util = r_limit / r_actual if r_actual > 0.0 else math.inf
        r_margin = ((r_actual - r_limit) / r_limit) * 100.0
    margins.append(
        RequirementMargin(
            name="resistance",
            label="Resistencia (R_FPF)",
            actual_value=r_actual,
            limit_value=r_limit,
            unit="-",
            direction=">=",
            utilization=r_util,
            margin_pct=r_margin,
            satisfied=r_actual >= r_limit - 1e-12,
        )
    )

    # 2. Deformación máxima |eps0| <= max_eps0
    if requirements.max_eps0 is not None:
        val = candidate.max_eps0
        lim = requirements.max_eps0
        margins.append(
            RequirementMargin(
                name="max_eps0",
                label="Deformación máx. |ε⁰|",
                actual_value=val,
                limit_value=lim,
                unit="%",
                direction="<=",
                utilization=val / lim,
                margin_pct=((lim - val) / lim) * 100.0,
                satisfied=val <= lim + 1e-12,
            )
        )

    # 3. Curvatura máxima |kappa| <= max_kappa_m
    if requirements.max_kappa_m is not None:
        val = candidate.max_kappa_m
        lim = requirements.max_kappa_m
        margins.append(
            RequirementMargin(
                name="max_kappa_m",
                label="Curvatura máx. |κ|",
                actual_value=val,
                limit_value=lim,
                unit="1/m",
                direction="<=",
                utilization=val / lim,
                margin_pct=((lim - val) / lim) * 100.0,
                satisfied=val <= lim + 1e-12,
            )
        )

    # 4. Rigidez membrana mínima Ex >= min_ex_gpa
    if requirements.min_ex_gpa is not None:
        val = candidate.ex_gpa
        lim = requirements.min_ex_gpa
        margins.append(
            RequirementMargin(
                name="min_ex_gpa",
                label="Rigidez efectiva Ex",
                actual_value=val,
                limit_value=lim,
                unit="GPa",
                direction=">=",
                utilization=lim / val if val > 0.0 else math.inf,
                margin_pct=((val - lim) / lim) * 100.0,
                satisfied=val + 1e-12 >= lim,
            )
        )

    # 5. Rigidez flexional mínima Exf >= min_exf_gpa
    if requirements.min_exf_gpa is not None:
        val = candidate.exf_gpa
        lim = requirements.min_exf_gpa
        margins.append(
            RequirementMargin(
                name="min_exf_gpa",
                label="Rigidez flexional Exf",
                actual_value=val,
                limit_value=lim,
                unit="GPa",
                direction=">=",
                utilization=lim / val if val > 0.0 else math.inf,
                margin_pct=((val - lim) / lim) * 100.0,
                satisfied=val + 1e-12 >= lim,
            )
        )

    gov = max(margins, key=lambda m: m.utilization)
    prev_txt = ""
    if previous_n_summary is not None:
        prev_txt = (
            f" En n - 2 = {previous_n_summary.n}: {previous_n_summary.passed_strength}/"
            f"{previous_n_summary.evaluated} cumplieron R y "
            f"{previous_n_summary.passed_stiffness}/{previous_n_summary.evaluated} "
            "cumplieron rigidez."
        )
    summary_text = (
        f"Requisito gobernante: {gov.label} "
        f"(utilización {gov.utilization * 100.0:.1f} %, margen {gov.margin_pct:.1f} %).{prev_txt}"
    )

    return GoverningRequirementInfo(
        governing_name=gov.name,
        governing_label=gov.label,
        margins=margins,
        previous_n_summary=previous_n_summary,
        summary_text=summary_text,
    )


def compare_with_quasi_isotropic(
    optimal: InverseCandidate,
    material: Material,
    N: np.ndarray | Sequence[float],
    M: np.ndarray | Sequence[float],
    requirements: DesignRequirements,
    ply_thickness: float | None = None,
    criterion: FailureCriterion = FailureCriterion.TSAI_WU,
    d: float = 1e-3,
    max_n_qi: int = 160,
) -> QuasiIsotropicComparison:
    """Compara el óptimo contra el cuasi-isótropo [0/±45/90]_ms más delgado (§5.2)."""
    t = ply_thickness if ply_thickness is not None else material.default_thickness
    N_arr = np.asarray(N, dtype=float)
    M_arr = np.asarray(M, dtype=float)
    base_half = [0.0, 45.0, -45.0, 90.0]

    max_m = max(1, max_n_qi // 8)
    for m in range(1, max_m + 1):
        half_angles = base_half * m
        plies = [
            Ply(angle=ang, thickness=t, material=material, criterion=criterion)
            for ang in half_angles
        ]
        qi_lam = Laminate(
            name=f"Cuasi-isótropo [0/±45/90]_{m}s",
            plies=plies,
            symmetric=True,
            with_middle_layer=False,
        )
        clt_res = solve_clt(qi_lam, N_arr, M_arr)
        eng = compute_engineering_constants(clt_res.abd)
        fail_res = evaluate_laminate_failure(clt_res, qi_lam)
        assert fail_res.r_fpf is not None

        r_fpf = float(fail_res.r_fpf)
        max_eps0 = float(np.max(np.abs(clt_res.eps0)))
        max_kappa_m = float(np.max(np.abs(clt_res.kappa_m)))
        ex_gpa = eng.with_poisson.Ex / 1000.0
        exf_gpa = eng.with_poisson.Exf / 1000.0

        ok = r_fpf >= requirements.r_min - 1e-12
        if requirements.max_eps0 is not None and max_eps0 > requirements.max_eps0 + 1e-12:
            ok = False
        if requirements.max_kappa_m is not None and max_kappa_m > requirements.max_kappa_m + 1e-12:
            ok = False
        if requirements.min_ex_gpa is not None and ex_gpa + 1e-12 < requirements.min_ex_gpa:
            ok = False
        if requirements.min_exf_gpa is not None and exf_gpa + 1e-12 < requirements.min_exf_gpa:
            ok = False

        if ok:
            prog = run_progressive_failure(qi_lam, N_arr, M_arr, d=d, criterion=criterion)
            n_qi = qi_lam.num_plies
            h_qi = qi_lam.total_thickness
            sav_plies = n_qi - optimal.n
            sav_mm = h_qi - optimal.total_thickness
            sav_pct = (sav_plies / n_qi) * 100.0
            return QuasiIsotropicComparison(
                qi_laminate=qi_lam,
                qi_notation=qi_lam.compact_notation(),
                n_qi=n_qi,
                h_qi_mm=h_qi,
                r_fpf_qi=r_fpf,
                r_lpf_qi=prog.r_lpf,
                ex_qi_gpa=ex_gpa,
                exf_qi_gpa=exf_gpa,
                max_eps0_qi=max_eps0,
                max_kappa_m_qi=max_kappa_m,
                savings_plies=sav_plies,
                savings_thickness_mm=sav_mm,
                savings_pct=sav_pct,
                feasible_qi=True,
                message=(
                    f"Cuasi-isótropo mínimo {qi_lam.compact_notation()} (n={n_qi}, h={h_qi:.2f} mm): "
                    f"ahorro de {sav_plies} láminas ({sav_mm:.2f} mm, {sav_pct:.1f} %)."
                ),
            )

    return QuasiIsotropicComparison(
        qi_laminate=None,
        qi_notation="",
        n_qi=None,
        h_qi_mm=None,
        r_fpf_qi=None,
        r_lpf_qi=None,
        ex_qi_gpa=None,
        exf_qi_gpa=None,
        max_eps0_qi=None,
        max_kappa_m_qi=None,
        savings_plies=None,
        savings_thickness_mm=None,
        savings_pct=None,
        feasible_qi=False,
        message=f"Ningún cuasi-isótropo [0/±45/90]_ms cumple los requisitos hasta n={max_n_qi}.",
    )


def compare_s1_s2_s3(
    counts_detailed_half: tuple[int, int, int, int],
    material: Material,
    N: np.ndarray | Sequence[float],
    M: np.ndarray | Sequence[float],
    requirements: DesignRequirements,
    ply_thickness: float | None = None,
    criterion: FailureCriterion = FailureCriterion.TSAI_WU,
    max_consecutive: int = 4,
) -> list[SequenceComparisonEntry]:
    """Compara las secuencias S1, S2 y S3 (Tabla 1) para un mismo conteo (§5.3)."""
    cfg = InverseDesignConfig(
        material=material,
        N=N,
        M=M,
        requirements=requirements,
        n_min=8,
        n_max=max(8, 2 * sum(counts_detailed_half)),
        balanced=(counts_detailed_half[1] == counts_detailed_half[2]),
        max_consecutive=max_consecutive,
        criterion=criterion,
        ply_thickness=ply_thickness,
        include_analysis=False,
    )
    entries: list[SequenceComparisonEntry] = []
    for seq_type in SEQUENCE_ORDER:
        half_codes = _counts_to_codes_half(counts_detailed_half, seq_type)
        cand = _materialize_candidate(
            half_codes=half_codes,
            seq_type=seq_type,
            config=cfg,
            name=f"Comparación {seq_type}",
        )
        entries.append(
            SequenceComparisonEntry(
                seq_type=seq_type,
                notation=cand.laminate.compact_notation(),
                A=cand.clt_result.abd.A.copy(),
                D=cand.clt_result.abd.D.copy(),
                ex_gpa=cand.ex_gpa,
                exf_gpa=cand.exf_gpa,
                eps0=cand.clt_result.eps0.copy(),
                kappa_m=cand.clt_result.kappa_m.copy(),
                r_fpf=cand.r_fpf,
                critical_plies=list(cand.failure_result.critical_plies),
                max_consecutive=cand.max_consecutive,
                is_feasible=cand.is_feasible,
            )
        )
    return entries


def compare_balanced_vs_unbalanced(config: InverseDesignConfig) -> UnbalancedComparison:
    """Compara el diseño óptimo balanceado vs sin restricción de balance (§5.5)."""
    cfg_bal = InverseDesignConfig(
        material=config.material,
        N=config.N,
        M=config.M,
        requirements=config.requirements,
        n_min=config.n_min,
        n_max=config.n_max,
        balanced=True,
        max_consecutive=config.max_consecutive,
        d=config.d,
        criterion=config.criterion,
        ply_thickness=config.ply_thickness,
        include_analysis=config.include_analysis,
    )
    cfg_unbal = InverseDesignConfig(
        material=config.material,
        N=config.N,
        M=config.M,
        requirements=config.requirements,
        n_min=config.n_min,
        n_max=config.n_max,
        balanced=False,
        max_consecutive=config.max_consecutive,
        d=config.d,
        criterion=config.criterion,
        ply_thickness=config.ply_thickness,
        include_analysis=config.include_analysis,
    )

    res_bal = run_inverse_design(cfg_bal)
    res_unbal = run_inverse_design(cfg_unbal)

    def _extract_coupling(
        res: InverseDesignResult,
    ) -> tuple[int | None, float | None, float | None, float | None, float | None]:
        if not res.feasible or res.optimal is None:
            return None, None, None, None, None
        opt = res.optimal
        A = opt.clt_result.abd.A
        a16 = float(A[0, 2])
        a26 = float(A[1, 2])
        g_design = float(opt.clt_result.eps0[2])
        uni_clt = solve_clt(opt.laminate, (100.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        g_uni = float(uni_clt.eps0[2])
        return opt.n, a16, a26, g_design, g_uni

    n_b, a16_b, a26_b, g_b, gu_b = _extract_coupling(res_bal)
    n_u, a16_u, a26_u, g_u, gu_u = _extract_coupling(res_unbal)

    savings_plies: int | None = None
    if n_b is not None and n_u is not None:
        savings_plies = n_b - n_u

    if n_b is not None and n_u is not None:
        summary_text = (
            f"Balanceado: n={n_b} (A16={a16_b:.3g}, A26={a26_b:.3g}); "
            f"Sin balance: n={n_u} (A16={a16_u:.3g}, A26={a26_u:.3g}, "
            f"γxy⁰_uniaxial={gu_u:.3e})."
        )
    else:
        summary_text = "No fue posible obtener ambos diseños (balanceado y sin balance) en el rango dado."

    return UnbalancedComparison(
        balanced_result=res_bal,
        unbalanced_result=res_unbal,
        n_balanced=n_b,
        n_unbalanced=n_u,
        savings_plies=savings_plies,
        A16_balanced=a16_b,
        A26_balanced=a26_b,
        A16_unbalanced=a16_u,
        A26_unbalanced=a26_u,
        gamma_xy0_balanced=g_b,
        gamma_xy0_unbalanced=g_u,
        gamma_xy0_uniaxial_balanced=gu_b,
        gamma_xy0_uniaxial_unbalanced=gu_u,
        summary_text=summary_text,
    )


# ---------------------------------------------------------------------------
# Función principal de búsqueda inversa (§2.3)
# ---------------------------------------------------------------------------


def _build_unsatisfiable_message(
    config: InverseDesignConfig,
    summaries: list[NSearchSummary],
) -> str:
    reasons_seen: list[str] = []
    for s in summaries:
        for r in s.failure_reasons:
            if r not in reasons_seen:
                reasons_seen.append(r)

    best_r_vals = [s.best_r for s in summaries if s.best_r is not None]
    best_r_txt = ""
    if best_r_vals:
        max_r = max(best_r_vals)
        best_r_txt = (
            f" Mejor R alcanzado: {max_r:.4f}."
            if not math.isinf(max_r)
            else " Mejor R alcanzado: ∞."
        )

    reasons_txt = ", ".join(reasons_seen) if reasons_seen else "ningún candidato factible"
    return (
        f"No se encontró ningún laminado factible entre n={config.n_min} y n={config.n_max}. "
        f"Restricciones limitantes observadas: {reasons_txt}.{best_r_txt}"
    )


def run_inverse_design(config: InverseDesignConfig) -> InverseDesignResult:
    """Ejecuta el diseño inverso sistemático (§2.3), Paso 5 y análisis (§2.4, §5)."""
    evaluator = _FastEvaluator(config)
    n_summaries: list[NSearchSummary] = []
    redistribution_log: list[str] = []

    selected_outcome: _FastEvalOutcome | None = None
    selected_was_redistributed = False
    selected_original_half: tuple[int, ...] | None = None
    feasible_outcomes_at_n: list[_FastEvalOutcome] = []

    for n in range(config.n_min, config.n_max + 1, 2):
        counts_list = generate_family_counts(n, balanced=config.balanced)
        evaluated = 0
        passed_strength = 0
        passed_stiffness = 0
        passed_all_before_consec = 0

        best_r_in_n: float | None = None
        best_codes_in_n: tuple[int, ...] | None = None
        n_reasons: list[str] = []
        raw_feasible: list[_FastEvalOutcome] = []
        mem_cache: dict[tuple[int, int, int, int], tuple[np.ndarray, float, float, bool]] = {}

        for counts_half in counts_list:
            eps0, ex_gpa, max_eps0, _ = evaluator.eval_membrane_props(n, counts_half)
            mem_cache[counts_half] = (eps0, ex_gpa, max_eps0, True)

            for seq_type in SEQUENCE_ORDER:
                half_codes = _counts_to_codes_half(counts_half, seq_type)
                out = evaluator.eval_sequence(
                    n=n,
                    counts_half=counts_half,
                    half_codes=half_codes,
                    seq_type=seq_type,
                    eps0=eps0,
                    ex_gpa=ex_gpa,
                    max_eps0=max_eps0,
                )
                evaluated += 1
                if out.meets_strength:
                    passed_strength += 1
                if out.meets_stiffness:
                    passed_stiffness += 1
                for rsn in out.stiffness_reasons:
                    if rsn not in n_reasons:
                        n_reasons.append(rsn)

                if best_r_in_n is None or (
                    not math.isinf(best_r_in_n) and (math.isinf(out.r_fpf) or out.r_fpf > best_r_in_n)
                ):
                    best_r_in_n = out.r_fpf
                    best_codes_in_n = out.half_codes

                if out.is_feasible_raw:
                    passed_all_before_consec += 1
                    raw_feasible.append(out)

        raw_feasible.sort(key=_rank_key)

        # Evaluar factibilidad final (directa o con Paso 5) dentro del mismo n
        passed_final_count = 0
        chosen_for_n: _FastEvalOutcome | None = None
        chosen_redist = False
        chosen_orig_half: tuple[int, ...] | None = None
        final_outcomes_dedup: dict[tuple[int, ...], _FastEvalOutcome] = {}

        for cand in raw_feasible:
            if cand.meets_consecutive:
                passed_final_count += 1
                final_outcomes_dedup.setdefault(cand.half_codes, cand)
                if chosen_for_n is None:
                    chosen_for_n = cand
                    chosen_redist = False
                    chosen_orig_half = None
            else:
                eps0, ex_gpa, max_eps0, _ = mem_cache[cand.counts_half]
                redist_out = _redistribute_candidate(
                    cand=cand,
                    evaluator=evaluator,
                    eps0=eps0,
                    ex_gpa=ex_gpa,
                    max_eps0=max_eps0,
                )
                orig_not = _format_quick_notation(cand.half_codes)
                if redist_out is not None:
                    passed_final_count += 1
                    final_outcomes_dedup.setdefault(redist_out.half_codes, redist_out)
                    new_not = _format_quick_notation(redist_out.half_codes)
                    redistribution_log.append(
                        f"n={n}: Paso 5 activado en {cand.seq_type} {orig_not} "
                        f"(consecutivas={cand.max_consec} > {config.max_consecutive}) -> "
                        f"redistribuido a {new_not} (consecutivas={redist_out.max_consec}, "
                        f"R={redist_out.r_fpf:.4f})."
                    )
                    if chosen_for_n is None:
                        chosen_for_n = redist_out
                        chosen_redist = True
                        chosen_orig_half = cand.half_codes
                else:
                    redistribution_log.append(
                        f"n={n}: Paso 5 en {cand.seq_type} {orig_not} "
                        f"(consecutivas={cand.max_consec} > {config.max_consecutive}) "
                        "no halló redistribución válida que cumpla todos los requisitos; "
                        "se prueba siguiente candidato."
                    )

        if raw_feasible and chosen_for_n is None and f"máx consecutivas <= {config.max_consecutive}" not in n_reasons:
            n_reasons.append(f"máx consecutivas <= {config.max_consecutive}")

        best_not = _format_quick_notation(best_codes_in_n) if best_codes_in_n else ""
        n_summaries.append(
            NSearchSummary(
                n=n,
                evaluated=evaluated,
                passed_strength=passed_strength,
                passed_stiffness=passed_stiffness,
                passed_all_before_consec=passed_all_before_consec,
                passed_consecutive=passed_final_count,
                best_r=best_r_in_n,
                best_notation=best_not,
                failure_reasons=n_reasons,
            )
        )

        if chosen_for_n is not None:
            selected_outcome = chosen_for_n
            selected_was_redistributed = chosen_redist
            selected_original_half = chosen_orig_half
            feasible_outcomes_at_n = list(final_outcomes_dedup.values())
            feasible_outcomes_at_n.sort(key=_rank_key)
            break

    if selected_outcome is None:
        msg = _build_unsatisfiable_message(config, n_summaries)
        return InverseDesignResult(
            feasible=False,
            config=config,
            optimal=None,
            mandatory_10_fields=None,
            n_summaries=n_summaries,
            feasible_at_n_min=[],
            redistribution_log=redistribution_log,
            governing_requirement=None,
            quasi_isotropic_comparison=None,
            s1_s2_s3_comparison=[],
            message=msg,
        )

    optimal = _materialize_candidate(
        half_codes=selected_outcome.half_codes,
        seq_type=selected_outcome.seq_type,
        config=config,
        was_redistributed=selected_was_redistributed,
        original_half_codes=selected_original_half,
        name=f"Óptimo {selected_outcome.seq_type}",
    )

    feasible_at_n_min: list[InverseCandidate] = []
    for fout in feasible_outcomes_at_n:
        if fout.half_codes == selected_outcome.half_codes:
            feasible_at_n_min.append(optimal)
        else:
            feasible_at_n_min.append(
                _materialize_candidate(
                    half_codes=fout.half_codes,
                    seq_type=fout.seq_type,
                    config=config,
                    was_redistributed=("redistribuido" in fout.seq_type),
                    name=f"Factible {fout.seq_type}",
                )
            )

    mandatory_10 = build_mandatory_10_fields(
        optimal,
        config.N_array,
        config.M_array,
        d=config.d,
        criterion=config.criterion,
    )
    optimal.r_lpf = mandatory_10.r_lpf
    optimal.progressive_failure = mandatory_10.progressive_failure

    gov_req: GoverningRequirementInfo | None = None
    qi_comp: QuasiIsotropicComparison | None = None
    s123_comp: list[SequenceComparisonEntry] = []

    if config.include_analysis:
        prev_summary = n_summaries[-2] if len(n_summaries) >= 2 else None
        gov_req = analyze_governing_requirement(
            optimal,
            config.requirements,
            previous_n_summary=prev_summary,
        )
        qi_comp = compare_with_quasi_isotropic(
            optimal=optimal,
            material=config.material,
            N=config.N_array,
            M=config.M_array,
            requirements=config.requirements,
            ply_thickness=config.effective_ply_thickness,
            criterion=config.criterion,
            d=config.d,
            max_n_qi=max(config.n_max, 160),
        )
        h0, hp, hn, h90 = selected_outcome.counts_half
        s123_comp = compare_s1_s2_s3(
            counts_detailed_half=(h0, hp, hn, h90),
            material=config.material,
            N=config.N_array,
            M=config.M_array,
            requirements=config.requirements,
            ply_thickness=config.effective_ply_thickness,
            criterion=config.criterion,
            max_consecutive=config.max_consecutive,
        )

    r_txt = "∞" if math.isinf(optimal.r_fpf) else f"{optimal.r_fpf:.4f}"
    lpf_txt = "∞" if math.isinf(mandatory_10.r_lpf) else f"{mandatory_10.r_lpf:.4f}"
    msg = (
        f"Diseño óptimo encontrado en n={optimal.n} láminas (h={optimal.total_thickness:.2f} mm): "
        f"{optimal.laminate.compact_notation()} ({optimal.seq_type}), "
        f"R_FPF={r_txt}, R_LPF={lpf_txt}."
    )

    return InverseDesignResult(
        feasible=True,
        config=config,
        optimal=optimal,
        mandatory_10_fields=mandatory_10,
        n_summaries=n_summaries,
        feasible_at_n_min=feasible_at_n_min,
        redistribution_log=redistribution_log,
        governing_requirement=gov_req,
        quasi_isotropic_comparison=qi_comp,
        s1_s2_s3_comparison=s123_comp,
        message=msg,
    )


__all__ = [
    "ALLOWED_ANGLES",
    "DesignRequirements",
    "GoverningRequirementInfo",
    "InverseCandidate",
    "InverseDesignConfig",
    "InverseDesignResult",
    "Mandatory10Fields",
    "NSearchSummary",
    "QuasiIsotropicComparison",
    "RequirementMargin",
    "SEQUENCE_ORDER",
    "SequenceComparisonEntry",
    "UnbalancedComparison",
    "analyze_governing_requirement",
    "build_mandatory_10_fields",
    "compare_balanced_vs_unbalanced",
    "compare_s1_s2_s3",
    "compare_with_quasi_isotropic",
    "generate_family_counts",
    "generate_half_sequence",
    "max_consecutive_plies",
    "min_plies_per_family",
    "run_inverse_design",
]
