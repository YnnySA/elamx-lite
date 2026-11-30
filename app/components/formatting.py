# Implements: R1 (interfaz en español) y R4 (resultados en unidades SI)
"""Utilidades puras de formato numérico y conversión de unidades para la interfaz."""

from __future__ import annotations

import math
from typing import Sequence

import pandas as pd

INF = "∞"


def fmt_num(value: float | int | None, nd: int = 4, inf: str = INF) -> str:
    """Formatea un número finito; usa ``∞`` para infinitos y ``—`` para None/NaN."""
    if value is None:
        return "—"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(val):
        return "—"
    if math.isinf(val):
        return inf if val > 0 else f"-{inf}"
    if abs(val) < 1e-12:
        return "0"
    return f"{val:.{nd}f}"


def fmt_sig(value: float | int | None, sig: int = 4, inf: str = INF) -> str:
    """Formatea con cifras significativas (útil para magnitudes muy pequeñas)."""
    if value is None:
        return "—"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(val):
        return "—"
    if math.isinf(val):
        return inf if val > 0 else f"-{inf}"
    if abs(val) < 1e-15:
        return "0"
    return f"{val:.{sig}g}"


def fmt_vec(vector: Sequence[float] | None, nd: int = 4) -> str:
    if vector is None:
        return "—"
    return "(" + ", ".join(fmt_num(v, nd) for v in vector) + ")"


def fmt_eps_milli(value: float | None, nd: int = 4) -> str:
    """Deformación adimensional expresada en 10⁻³."""
    if value is None:
        return "—"
    return fmt_num(float(value) * 1000.0, nd)


def fmt_pct(value: float | None, nd: int = 3) -> str:
    """Fracción adimensional expresada en porcentaje."""
    if value is None:
        return "—"
    return f"{fmt_num(float(value) * 100.0, nd)} %"


def fmt_gpa(mpa_value: float | None, nd: int = 2) -> str:
    """Convierte un módulo en MPa a GPa para mostrarlo."""
    if mpa_value is None:
        return "—"
    return fmt_num(float(mpa_value) / 1000.0, nd)


def fmt_input(value: float) -> str:
    """Formato compacto para precargar cajas de texto (sin ceros sobrantes)."""
    val = float(value)
    if abs(val - round(val)) < 1e-12:
        return str(int(round(val)))
    return f"{val:g}"


def matrix_df(matrix, labels: Sequence[str], nd: int = 3) -> pd.DataFrame:
    """Convierte una matriz NumPy en DataFrame redondeado con etiquetas x–y–s."""
    rounded = [[round(float(matrix[i, j]), nd) for j in range(len(labels))] for i in range(len(labels))]
    return pd.DataFrame(rounded, index=list(labels), columns=list(labels))


def ascii_layup(text: str) -> str:
    """Convierte subíndices Unicode a dígitos ASCII para poder editar la secuencia."""
    translation = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    return text.translate(translation)
