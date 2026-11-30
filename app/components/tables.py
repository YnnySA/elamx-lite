# Implements: R1 y R4 (tabla capa a capa, fallo progresivo y 10 campos)
"""Tablas de resultados: caras superior/inferior, fallo progresivo y campos §2.4."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from components.formatting import fmt_eps_milli, fmt_num, fmt_pct, fmt_vec


def _rf_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val


def layer_faces_dataframe(clt, failure) -> pd.DataFrame:
    """Construye la tabla capa a capa con caras superior e inferior y RF."""
    rows: list[dict[str, Any]] = []
    by_index = {item.ply_index: item for item in failure.ply_results}
    for layer in clt.layers:
        ply = by_index.get(layer.ply_index)
        for face, sigma_xy, sigma_12, rf, mode, submode in (
            (
                "Sup.",
                layer.sigma_xy_sup,
                layer.sigma_12_sup,
                None if ply is None else ply.rf_sup,
                "" if ply is None else ply.mode_sup,
                "" if ply is None else ply.submode_sup,
            ),
            (
                "Inf.",
                layer.sigma_xy_inf,
                layer.sigma_12_inf,
                None if ply is None else ply.rf_inf,
                "" if ply is None else ply.mode_inf,
                "" if ply is None else ply.submode_inf,
            ),
        ):
            rows.append(
                {
                    "Lámina": layer.ply_index,
                    "Cara": face,
                    "θ [°]": round(float(layer.angle), 3),
                    "z [mm]": round(float(layer.z_sup if face == "Sup." else layer.z_inf), 4),
                    "σx [MPa]": round(float(sigma_xy[0]), 3),
                    "σy [MPa]": round(float(sigma_xy[1]), 3),
                    "τxy [MPa]": round(float(sigma_xy[2]), 3),
                    "σ1 [MPa]": round(float(sigma_12[0]), 3),
                    "σ2 [MPa]": round(float(sigma_12[1]), 3),
                    "τ12 [MPa]": round(float(sigma_12[2]), 3),
                    "RF": _rf_or_none(rf),
                    "Modo": mode,
                    "Submodo": submode,
                }
            )
    return pd.DataFrame(rows)


def _highlight_low_rf(row: pd.Series) -> list[str]:
    rf = row.get("RF")
    if isinstance(rf, (int, float)) and not math.isnan(float(rf)) and not math.isinf(float(rf)) and float(rf) < 1.0:
        return ["background-color: #fecaca; color: #7f1d1d"] * len(row)
    return [""] * len(row)


def render_layer_table(clt, failure) -> None:
    """Renderiza la tabla capa a capa resaltando las caras con RF < 1."""
    st.markdown("#### Tensiones y factores de reserva por lámina")
    df = layer_faces_dataframe(clt, failure)
    styled = df.style.apply(_highlight_low_rf, axis=1).format(
        {
            "θ [°]": "{:.1f}",
            "z [mm]": "{:.4f}",
            "σx [MPa]": "{:.3f}",
            "σy [MPa]": "{:.3f}",
            "τxy [MPa]": "{:.3f}",
            "σ1 [MPa]": "{:.3f}",
            "σ2 [MPa]": "{:.3f}",
            "τ12 [MPa]": "{:.3f}",
            "RF": lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt_num(v, 4),
        },
        na_rep="—",
    )
    st.dataframe(styled, width="stretch", height=min(720, 36 * (len(df) + 1)))
    st.caption("Filas resaltadas: RF < 1 (la lámina no resiste la carga de diseño).")


def render_critical_plies(failure) -> None:
    """Lista TODAS las láminas críticas empatadas, sin truncamiento."""
    if not failure.has_failure_data or failure.r_fpf is None:
        st.info("El material no posee resistencias definidas; no se calcula el factor de reserva.")
        return
    if math.isinf(failure.r_fpf):
        st.info("Con la carga actual ninguna lámina alcanza la falla (R → ∞).")
        return

    st.metric("R_FPF — primera falla de lámina", fmt_num(failure.r_fpf, 4))
    critical = failure.critical_plies
    st.markdown(f"**Lámina(s) crítica(s): {len(critical)}**")
    rows = [
        {
            "Lámina": item.ply_index,
            "θ [°]": round(float(item.angle), 3),
            "Cara": "Superior" if item.critical_face == "sup" else "Inferior",
            "RF": round(float(item.rf), 6),
            "Modo": item.mode,
            "Submodo": item.submode,
        }
        for item in critical
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    indices = ", ".join(str(item.ply_index) for item in critical)
    st.caption(f"Láminas críticas empatadas: {indices}.")


def pf_steps_dataframe(pf) -> pd.DataFrame:
    rows = []
    for step in pf.steps:
        rows.append(
            {
                "Paso": step.step,
                "Factor de carga R": round(float(step.load_factor), 6),
                "Láminas": ", ".join(str(i) for i in step.failed_plies),
                "θ [°]": ", ".join(fmt_num(a, 1) for a in step.angles),
                "Modo": step.mode,
                "Submodos": ", ".join(step.submodes),
            }
        )
    return pd.DataFrame(rows)


def render_progressive_failure(pf) -> None:
    """Muestra R_FPF, R_LPF y la secuencia completa de fallas."""
    c1, c2, c3 = st.columns(3)
    c1.metric("R_FPF", fmt_num(pf.r_fpf, 4))
    c2.metric("R_LPF", fmt_num(pf.r_lpf, 4))
    c3.metric("R_LPF / R_FPF", fmt_num(pf.ratio_lpf_fpf, 4) if pf.ratio_lpf_fpf else "—")
    st.caption(pf.message)
    if pf.terminated_zero_load:
        st.info("Carga nula: {N} = {M} = 0; no se produce falla.")
        return
    if pf.terminated_all_matrix_zero_fiber:
        st.warning(
            "Todas las láminas fallaron por matriz y presentan σ1 ≈ 0 en las fibras; "
            "no existe falla última de fibra finita (R_LPF = ∞)."
        )
    if pf.steps:
        st.markdown("#### Secuencia de fallas")
        st.dataframe(pf_steps_dataframe(pf), width="stretch", hide_index=True)


def render_mandatory_10_fields(fields) -> None:
    """Renderiza los 10 campos obligatorios de la Sección 2.4 (módulo inverso)."""
    effective = fields.effective_properties
    effective_text = (
        f"Ex={fmt_num(effective.get('Ex'), 2)} GPa; Ey={fmt_num(effective.get('Ey'), 2)} GPa; "
        f"Gxy={fmt_num(effective.get('Gxy'), 2)} GPa; νxy={fmt_num(effective.get('nuxy'), 4)}; "
        f"Exf={fmt_num(effective.get('Exf'), 2)} GPa; Eyf={fmt_num(effective.get('Eyf'), 2)} GPa; "
        f"Gxyf={fmt_num(effective.get('Gxyf'), 2)} GPa; νxyf={fmt_num(effective.get('nuxyf'), 4)}"
    )
    critical = ", ".join(
        f"{c.ply_index} ({fmt_num(c.angle, 1)}°, {fmt_num(c.rf, 4)})" for c in fields.critical_plies
    )
    steps = " → ".join(
        f"{s.step}: {fmt_num(s.load_factor, 4)} ({s.mode})" for s in fields.progressive_failure_steps
    )
    rows = [
        ("1. Secuencia de apilamiento", fields.compact_notation),
        ("2. Número de láminas", str(fields.num_plies)),
        ("3. Espesor total", f"{fmt_num(fields.total_thickness_mm, 4)} mm"),
        ("4. Propiedades efectivas", effective_text),
        ("5. {ε⁰}", fmt_vec(tuple(v * 1000.0 for v in fields.eps0), 4) + " ×10⁻³"),
        ("6. {κ}", fmt_vec(fields.kappa_m, 4) + " m⁻¹"),
        ("7. R_FPF", fmt_num(fields.r_fpf, 4)),
        ("8. Lámina crítica", critical or "—"),
        ("9. R_LPF", fmt_num(fields.r_lpf, 4)),
        ("10. Secuencia de fallas", steps or "—"),
    ]
    st.markdown("#### Los 10 campos obligatorios de la Sección 2.4")
    st.dataframe(pd.DataFrame(rows, columns=["Campo", "Valor"]), width="stretch", hide_index=True)


def direct_10_fields_dataframe(ctx: Mapping[str, Any], pf) -> pd.DataFrame:
    """Construye los 10 campos §2.4 para el laminado actual del módulo directo."""
    laminate = ctx["laminate"]
    engineering = ctx["engineering"]
    clt = ctx["clt"]
    failure = ctx["failure"]

    if engineering is not None:
        wp = engineering.with_poisson
        effective_text = (
            f"Ex={fmt_num(wp.Ex / 1000.0, 2)} GPa; Ey={fmt_num(wp.Ey / 1000.0, 2)} GPa; "
            f"Gxy={fmt_num(wp.Gxy / 1000.0, 2)} GPa; νxy={fmt_num(wp.nuxy, 4)}; "
            f"Exf={fmt_num(wp.Exf / 1000.0, 2)} GPa; Eyf={fmt_num(wp.Eyf / 1000.0, 2)} GPa; "
            f"Gxyf={fmt_num(wp.Gxyf / 1000.0, 2)} GPa; νxyf={fmt_num(wp.nuxyf, 4)}"
        )
    else:
        effective_text = "—"

    if failure is not None and failure.critical_plies:
        critical = ", ".join(
            f"{c.ply_index} ({fmt_num(c.angle, 1)}°, {fmt_num(c.rf, 4)})" for c in failure.critical_plies
        )
    else:
        critical = "—"

    if pf is not None:
        steps = " → ".join(
            f"{s.step}: {fmt_num(s.load_factor, 4)} ({s.mode})" for s in pf.steps
        )
        r_fpf = fmt_num(pf.r_fpf, 4)
        r_lpf = fmt_num(pf.r_lpf, 4)
    else:
        steps = "Ejecute el fallo progresivo para obtener la secuencia."
        r_fpf = fmt_num(failure.r_fpf, 4) if failure is not None else "—"
        r_lpf = "—"

    eps0 = "—" if clt is None else fmt_vec(tuple(v * 1000.0 for v in clt.eps0), 4) + " ×10⁻³"
    kappa = "—" if clt is None else fmt_vec(clt.kappa_m, 4) + " m⁻¹"

    rows = [
        ("1. Secuencia de apilamiento", laminate.compact_notation()),
        ("2. Número de láminas", str(laminate.num_plies)),
        ("3. Espesor total", f"{fmt_num(laminate.total_thickness, 4)} mm"),
        ("4. Propiedades efectivas", effective_text),
        ("5. {ε⁰}", eps0),
        ("6. {κ}", kappa),
        ("7. R_FPF", r_fpf),
        ("8. Lámina crítica", critical),
        ("9. R_LPF", r_lpf),
        ("10. Secuencia de fallas", steps),
    ]
    return pd.DataFrame(rows, columns=["Campo", "Valor"])
