# Implements: specs/models.md
"""Modelos de dominio, validadores físicos y parser de secuencias de apilamiento."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import numpy as np


_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_DIGIT_TO_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def safe_parse_float(value: str | int | float) -> float:
    """Convierte entradas numéricas aceptando coma o punto decimal sin corromper separadores."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Se esperaba un valor numérico, no un booleano.")

    if isinstance(value, (int, float, np.number)):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError("El valor numérico no puede ser NaN ni infinito.")
        return x

    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("El valor numérico no puede estar vacío.")
        if "_" in s:
            raise ValueError(f"Formato numérico inválido (guiones bajos no permitidos): '{value}'.")
        if any(ch.isspace() for ch in s):
            raise ValueError(f"Formato numérico inválido (espacios internos no permitidos): '{value}'.")
        if "," in s and "." in s:
            raise ValueError(
                f"Formato numérico inválido: no mezcle coma y punto decimal en '{value}'."
            )
        if s.count(",") > 1 or s.count(".") > 1:
            raise ValueError(
                f"Formato numérico inválido: múltiples separadores decimales en '{value}'."
            )

        s_norm = s.replace(",", ".")
        try:
            x = float(s_norm)
        except ValueError as exc:
            raise ValueError(f"Valor numérico inválido: '{value}'.") from exc

        if not math.isfinite(x):
            raise ValueError("El valor numérico no puede ser NaN ni infinito.")
        return x

    raise ValueError("Se esperaba un número o texto numérico.")


def _validate_finite_float(val: float, field_name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"'{field_name}' debe ser un número real finito.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"'{field_name}' no puede ser NaN ni infinito.")
    return fval


class FailureCriterion(str, Enum):
    """Criterios de falla implementados para láminas ortótropas."""

    TSAI_WU = "Tsai-Wu"
    MAX_STRESS = "Máxima Tensión"
    TSAI_HILL = "Tsai-Hill"

    @classmethod
    def from_str(cls, text: str) -> "FailureCriterion":
        if isinstance(text, cls):
            return text
        if not isinstance(text, str):
            raise ValueError(f"Criterio de falla inválido: {text!r}.")
        norm = text.strip().lower()
        aliases = {
            "tsai-wu": cls.TSAI_WU,
            "tsaiwu": cls.TSAI_WU,
            "tsai_wu": cls.TSAI_WU,
            "tsai wu": cls.TSAI_WU,
            "máxima tensión": cls.MAX_STRESS,
            "maxima tension": cls.MAX_STRESS,
            "máxima tension": cls.MAX_STRESS,
            "maxima tensión": cls.MAX_STRESS,
            "maxstress": cls.MAX_STRESS,
            "max_stress": cls.MAX_STRESS,
            "max stress": cls.MAX_STRESS,
            "max-stress": cls.MAX_STRESS,
            "tsai-hill": cls.TSAI_HILL,
            "tsaihill": cls.TSAI_HILL,
            "tsai_hill": cls.TSAI_HILL,
            "tsai hill": cls.TSAI_HILL,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValueError(
            f"Criterio de falla desconocido: '{text}'. Use 'Tsai-Wu', 'Máxima Tensión' o 'Tsai-Hill'."
        )


@dataclass
class Material:
    """Propiedades elásticas y de resistencia de una lámina ortótropa (MPa, mm)."""

    name: str
    E1: float
    E2: float
    nu12: float
    G12: float
    Xt: float | None = None
    Xc: float | None = None
    Yt: float | None = None
    Yc: float | None = None
    S: float | None = None
    f12_star: float = -0.5
    default_thickness: float = 0.15
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("El nombre del material no puede estar vacío.")

        self.E1 = _validate_finite_float(self.E1, "E1")
        self.E2 = _validate_finite_float(self.E2, "E2")
        self.nu12 = _validate_finite_float(self.nu12, "nu12")
        self.G12 = _validate_finite_float(self.G12, "G12")
        self.f12_star = _validate_finite_float(self.f12_star, "f12_star")
        self.default_thickness = _validate_finite_float(self.default_thickness, "default_thickness")

        if self.E1 <= 0.0:
            raise ValueError("El módulo longitudinal E₁ debe ser mayor que cero.")
        if self.E2 <= 0.0:
            raise ValueError("El módulo transversal E₂ debe ser mayor que cero.")
        if self.G12 <= 0.0:
            raise ValueError("El módulo de corte G₁₂ debe ser mayor que cero.")
        if self.default_thickness <= 0.0:
            raise ValueError("El espesor por defecto de la lámina debe ser mayor que cero.")

        nu21 = self.nu12 * (self.E2 / self.E1)
        delta = 1.0 - self.nu12 * nu21
        if delta <= 0.0:
            raise ValueError(
                "Inestabilidad elástica de Poisson: debe cumplirse 1 - ν₁₂·ν₂₁ > 0 "
                f"(actual: {delta:.6g})."
            )

        if not (-1.0 < self.f12_star < 1.0):
            raise ValueError(
                f"El coeficiente de interacción F12* debe cumplir -1 < F12* < 1 (actual: {self.f12_star})."
            )

        strength_fields = (
            ("Xt", self.Xt),
            ("Xc", self.Xc),
            ("Yt", self.Yt),
            ("Yc", self.Yc),
            ("S", self.S),
        )
        non_none = [fname for fname, val in strength_fields if val is not None]
        if 0 < len(non_none) < len(strength_fields):
            raise ValueError(
                "Debe ingresar las cinco resistencias (X, X′, Y, Y′, S) o dejar todas vacías."
            )

        for fname, val in strength_fields:
            if val is not None:
                fval = _validate_finite_float(val, fname)
                if fval <= 0.0:
                    raise ValueError(f"La resistencia '{fname}' debe ser estrictamente mayor que cero.")
                setattr(self, fname, fval)

    @property
    def nu21(self) -> float:
        return self.nu12 * (self.E2 / self.E1)

    @property
    def has_strengths(self) -> bool:
        return all(
            s is not None for s in (self.Xt, self.Xc, self.Yt, self.Yc, self.S)
        )


@dataclass
class Ply:
    """Lámina individual dentro de un laminado."""

    angle: float
    thickness: float
    material: Material
    criterion: FailureCriterion = FailureCriterion.TSAI_WU
    name: str = ""

    def __post_init__(self) -> None:
        self.angle = _validate_finite_float(self.angle, "angle")
        self.thickness = _validate_finite_float(self.thickness, "thickness")
        if self.thickness <= 0.0:
            raise ValueError("El espesor de la lámina debe ser mayor que cero.")
        if not isinstance(self.material, Material):
            raise ValueError("El campo 'material' debe ser una instancia de Material.")
        if isinstance(self.criterion, str) and not isinstance(self.criterion, FailureCriterion):
            self.criterion = FailureCriterion.from_str(self.criterion)
        elif not isinstance(self.criterion, FailureCriterion):
            raise ValueError("El criterio de falla debe ser una instancia de FailureCriterion.")


def _fmt_angle(angle: float) -> str:
    if abs(angle) <= 1e-9:
        return "0"
    rounded = round(angle)
    if abs(angle - rounded) <= 1e-9:
        return str(int(rounded))
    return f"{angle:g}"


def _to_subscript(n: int) -> str:
    return str(n).translate(_DIGIT_TO_SUB)


def _same_ply_props(a: Ply, b: Ply) -> bool:
    return (
        abs(a.thickness - b.thickness) <= 1e-9
        and a.material.name == b.material.name
        and a.criterion == b.criterion
    )


def _format_ply_sequence(seq: list[Ply]) -> str:
    tokens: list[str] = []
    i = 0
    n = len(seq)
    while i < n:
        # Detectar pares (+θ, -θ) con θ > 0
        if (
            i + 1 < n
            and seq[i].angle > 1e-9
            and abs(seq[i].angle + seq[i + 1].angle) <= 1e-9
            and _same_ply_props(seq[i], seq[i + 1])
        ):
            theta = seq[i].angle
            pairs = 1
            j = i + 2
            while (
                j + 1 < n
                and abs(seq[j].angle - theta) <= 1e-9
                and abs(seq[j + 1].angle + theta) <= 1e-9
                and _same_ply_props(seq[i], seq[j])
                and _same_ply_props(seq[i], seq[j + 1])
            ):
                pairs += 1
                j += 2
            ang_str = _fmt_angle(theta)
            if pairs == 1:
                tokens.append(f"±{ang_str}")
            else:
                tokens.append(f"(±{ang_str}){_to_subscript(pairs)}")
            i = j
            continue

        # Detectar láminas consecutivas iguales
        count = 1
        j = i + 1
        while (
            j < n
            and abs(seq[j].angle - seq[i].angle) <= 1e-9
            and _same_ply_props(seq[i], seq[j])
        ):
            count += 1
            j += 1

        ang_str = _fmt_angle(seq[i].angle)
        if count == 1:
            tokens.append(ang_str)
        else:
            tokens.append(f"{ang_str}{_to_subscript(count)}")
        i = j

    return "/".join(tokens)


def _split_layup_tokens(expr: str, context: str) -> list[str]:
    """Separa una expresión de apilamiento por '/' o ';' en profundidad de paréntesis 0."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Paréntesis de cierre inesperado en '{context}'.")
        if ch in ("/", ";") and depth == 0:
            parts.append("".join(buf).strip())
            buf.clear()
        else:
            buf.append(ch)
    if depth != 0:
        raise ValueError(f"Paréntesis sin cerrar en '{context}'.")
    parts.append("".join(buf).strip())

    if any(not p for p in parts):
        raise ValueError(f"Separador vacío en la secuencia '{context}'.")
    return parts


def _parse_angle_and_multiplier(raw_expr: str, full_token: str) -> tuple[float, int]:
    """Parsea un ángulo con posible sufijo '_k' o subíndice Unicode '₂'."""
    expr = raw_expr.strip()
    if not expr:
        raise ValueError(f"Ángulo vacío en el token '{full_token}'.")

    if "_" in expr:
        ang_part, mult_part = expr.rsplit("_", 1)
        mult_ascii = mult_part.strip().translate(_SUBSCRIPT_MAP)
        if not re.fullmatch(r"-?\d+", mult_ascii):
            raise ValueError(f"Multiplicador inválido en '{full_token}'.")
        mult = int(mult_ascii)
        if mult <= 0:
            raise ValueError(f"El multiplicador debe ser positivo en '{full_token}'.")
        return safe_parse_float(ang_part.strip()), mult

    sub_match = re.fullmatch(r"(.+?)([₀₁₂₃₄₅₆₇₈₉]+)", expr)
    if sub_match:
        ang_part = sub_match.group(1).strip()
        mult = int(sub_match.group(2).translate(_SUBSCRIPT_MAP))
        if mult <= 0:
            raise ValueError(f"El multiplicador debe ser positivo en '{full_token}'.")
        return safe_parse_float(ang_part), mult

    return safe_parse_float(expr), 1


def _expand_token_angles(token: str) -> list[float]:
    orig_tok = token.strip()
    if not orig_tok:
        raise ValueError("Token vacío en la secuencia de apilamiento.")

    # Grupo entre paréntesis (con posible anidación): (sub_tokens)k o (sub_tokens)_k
    if orig_tok.startswith("("):
        depth = 0
        close_idx = -1
        for idx, ch in enumerate(orig_tok):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Paréntesis de cierre inesperado en '{token}'.")
                if depth == 0:
                    close_idx = idx
                    break
        if close_idx == -1 or depth != 0:
            raise ValueError(f"Paréntesis sin cerrar en '{token}'.")

        inner = orig_tok[1:close_idx].strip()
        suffix = orig_tok[close_idx + 1 :].strip().translate(_SUBSCRIPT_MAP)
        if not inner:
            raise ValueError(f"Grupo entre paréntesis vacío en '{token}'.")

        mult = 1
        if suffix:
            mult_match = re.fullmatch(r"_?(-?\d+)", suffix)
            if not mult_match:
                raise ValueError(f"Paréntesis mal formados en el token '{token}'.")
            mult = int(mult_match.group(1))
            if mult <= 0:
                raise ValueError(f"El multiplicador debe ser positivo en '{token}'.")

        sub_parts = _split_layup_tokens(inner, token)
        sub_angles: list[float] = []
        for sp in sub_parts:
            sub_angles.extend(_expand_token_angles(sp))
        return sub_angles * mult

    if "(" in orig_tok or ")" in orig_tok:
        raise ValueError(f"Paréntesis desbalanceados o mal ubicados en '{token}'.")

    # Prefijo ±, +-, ∓, -+ con posible multiplicador _k o subíndice Unicode (ej. ±45₂, ±0,5₂)
    pm_match = re.fullmatch(r"(±|\+-|∓|-\+)(.+)", orig_tok)
    if pm_match:
        sign_prefix = pm_match.group(1)
        rest = pm_match.group(2).strip()
        angle, mult = _parse_angle_and_multiplier(rest, token)
        if sign_prefix in ("±", "+-"):
            pair = [angle, -angle]
        else:
            pair = [-angle, angle]
        return pair * mult

    angle, mult = _parse_angle_and_multiplier(orig_tok, token)
    return [angle] * mult


@dataclass
class Laminate:
    """Definición de un laminado compuesto (secuencia, simetría, eje z)."""

    name: str
    plies: list[Ply]
    symmetric: bool = False
    with_middle_layer: bool = False
    offset: float = 0.0
    invert_z: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("El nombre del laminado no puede estar vacío.")
        self.plies = list(self.plies)
        if len(self.plies) < 1:
            raise ValueError("El laminado debe contener al menos una lámina.")
        for ply in self.plies:
            if not isinstance(ply, Ply):
                raise ValueError("Todas las entradas de 'plies' deben ser instancias de Ply.")
        self.offset = _validate_finite_float(self.offset, "offset")

    def expanded_plies(self) -> list[Ply]:
        """Expande simetría, capa media e inversión de eje z (de +h/2 hacia -h/2)."""
        if self.symmetric:
            mirror_src = self.plies[:-1] if self.with_middle_layer else self.plies
            expanded = list(self.plies) + list(reversed(mirror_src))
        else:
            expanded = list(self.plies)
        if self.invert_z:
            expanded = list(reversed(expanded))
        return expanded

    @property
    def total_thickness(self) -> float:
        return sum(p.thickness for p in self.expanded_plies())

    @property
    def num_plies(self) -> int:
        return len(self.expanded_plies())

    def compact_notation(self) -> str:
        """Devuelve la notación compacta del laminado expandido (ej. '[(±45)₂/0/90]s')."""
        plies = self.expanded_plies()
        n = len(plies)
        is_even_sym = (
            n >= 2
            and n % 2 == 0
            and all(
                abs(plies[i].angle - plies[n - 1 - i].angle) <= 1e-9
                and _same_ply_props(plies[i], plies[n - 1 - i])
                for i in range(n // 2)
            )
        )
        if is_even_sym:
            inner = _format_ply_sequence(plies[: n // 2])
            return f"[{inner}]s"
        inner = _format_ply_sequence(plies)
        return f"[{inner}]"

    @staticmethod
    def parse_layup_string(
        text: str,
        material: Material,
        thickness: float,
        criterion: FailureCriterion = FailureCriterion.TSAI_WU,
    ) -> tuple[list[Ply], bool]:
        """Parsea una secuencia compacta (ej. '[0/±45/90]s', '[(±45)2/0/90]s').

        Retorna (plies_base, symmetric), donde `plies_base` contiene las láminas
        necesarias según el valor de `symmetric`.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("La secuencia de apilamiento no puede estar vacía.")
        thickness = _validate_finite_float(thickness, "thickness")
        if thickness <= 0.0:
            raise ValueError("El espesor de lámina debe ser mayor que cero.")

        raw = text.strip()
        is_symmetric = False
        if raw.endswith(("s", "S")):
            is_symmetric = True
            raw = raw[:-1].strip()

        raw_ascii = raw.translate(_SUBSCRIPT_MAP)
        outer_mult = 1
        if raw_ascii.startswith("["):
            m = re.fullmatch(r"\[(.+)\](?:_?(-?\d+))?", raw_ascii)
            if not m:
                raise ValueError(f"Corchetes mal formados en la secuencia '{text}'.")
            inner = m.group(1).strip()
            if "[" in inner or "]" in inner:
                raise ValueError(f"Corchetes anidados no permitidos en '{text}'.")
            if m.group(2) is not None:
                outer_mult = int(m.group(2))
                if outer_mult <= 0:
                    raise ValueError(f"El multiplicador externo debe ser positivo en '{text}'.")
        else:
            if "[" in raw_ascii or "]" in raw_ascii:
                raise ValueError(f"Corchetes mal ubicados en la secuencia '{text}'.")
            inner = raw_ascii
            # Necesitamos preservar subíndices Unicode si había tokens tipo 0₂ sin corchetes
            inner_orig = raw
            if not inner_orig:
                raise ValueError("La secuencia de apilamiento no puede estar vacía.")
            inner = inner_orig

        if not raw_ascii.startswith("["):
            src_inner = inner
        else:
            # Recuperar contenido original dentro de [...] para conservar subíndices Unicode en tokens
            rb_idx = raw.rfind("]")
            src_inner = raw[1:rb_idx].strip()

        if not src_inner:
            raise ValueError("La secuencia de apilamiento interior está vacía.")

        parts = _split_layup_tokens(src_inner, text)

        angles: list[float] = []
        for part in parts:
            angles.extend(_expand_token_angles(part))

        angles = angles * outer_mult
        if not angles:
            raise ValueError("La secuencia no produjo ninguna lámina.")

        plies = [
            Ply(angle=ang, thickness=thickness, material=material, criterion=criterion)
            for ang in angles
        ]
        return plies, is_symmetric


@dataclass
class DesignRequirements:
    """Requisitos de diseño estructural para el módulo inverso (§2.3 y Tabla 4)."""

    r_min: float = 1.0
    max_eps0: float | None = None
    max_kappa_m: float | None = None
    min_ex_gpa: float | None = None
    min_exf_gpa: float | None = None

    def __post_init__(self) -> None:
        self.r_min = _validate_finite_float(self.r_min, "r_min")
        if self.r_min <= 0.0:
            raise ValueError("El factor de reserva mínimo R_min debe ser mayor que cero.")
        for fname in ("max_eps0", "max_kappa_m", "min_ex_gpa", "min_exf_gpa"):
            val = getattr(self, fname)
            if val is not None:
                fval = _validate_finite_float(val, fname)
                if fval <= 0.0:
                    raise ValueError(f"El requisito '{fname}' debe ser mayor que cero.")
                setattr(self, fname, fval)


@dataclass
class LoadCase:
    """Caso de carga mecánica {N, M} y condiciones de contorno mixtas."""

    name: str
    N: tuple[float, float, float] = (0.0, 0.0, 0.0)
    M: tuple[float, float, float] = (0.0, 0.0, 0.0)
    load_type: str = ""
    material_name: str = ""
    requirements: DesignRequirements | None = None
    group_id: int | None = None
    description: str = ""
    prescribed_strain_mask: tuple[bool, ...] = (False, False, False, False, False, False)
    prescribed_strain_vals: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("El nombre del caso de carga no puede estar vacío.")
        self.N = self._validate_vec3(self.N, "N")
        self.M = self._validate_vec3(self.M, "M")

        if len(self.prescribed_strain_mask) != 6:
            raise ValueError("prescribed_strain_mask debe tener exactamente 6 elementos booleanos.")
        self.prescribed_strain_mask = tuple(bool(x) for x in self.prescribed_strain_mask)

        if len(self.prescribed_strain_vals) != 6:
            raise ValueError("prescribed_strain_vals debe tener exactamente 6 elementos numéricos.")
        self.prescribed_strain_vals = tuple(
            _validate_finite_float(v, f"prescribed_strain_vals[{i}]")
            for i, v in enumerate(self.prescribed_strain_vals)
        )

    @staticmethod
    def _validate_vec3(vec: Iterable[float], label: str) -> tuple[float, float, float]:
        items = list(vec)
        if len(items) != 3:
            raise ValueError(f"El vector '{label}' debe tener exactamente 3 componentes.")
        return (
            _validate_finite_float(items[0], f"{label}[0]"),
            _validate_finite_float(items[1], f"{label}[1]"),
            _validate_finite_float(items[2], f"{label}[2]"),
        )

    @property
    def N_array(self) -> np.ndarray:
        return np.array(self.N, dtype=float)

    @property
    def M_array(self) -> np.ndarray:
        return np.array(self.M, dtype=float)
