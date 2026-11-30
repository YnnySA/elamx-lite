# Implements: R1 y R2 (editor de laminado y matrices [Q]/[Q̄])
"""Vista del editor de laminado: secuencia, simetría, material y criterio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.formatting import fmt_num
from components.matrices import render_ply_stiffnesses
from state import CRITERIA, MATERIAL_KEYS, on_material_select_change


def _ply_table(abd) -> pd.DataFrame:
    rows = []
    for layer in abd.layers:
        rows.append(
            {
                "Lámina": layer.ply_index,
                "θ [°]": round(float(layer.angle), 3),
                "t [mm]": round(float(layer.thickness), 4),
                "z superior [mm]": round(float(layer.z_sup), 4),
                "z inferior [mm]": round(float(layer.z_inf), 4),
                "Material": layer.material.name,
            }
        )
    return pd.DataFrame(rows)


def _angle_counts(laminate) -> str:
    angles = [round(float(p.angle), 3) for p in laminate.expanded_plies()]
    counts = {angle: angles.count(angle) for angle in sorted(set(angles))}
    return " · ".join(f"{fmt_num(angle, 1)}°: {count}" for angle, count in counts.items())


def render(ctx) -> None:
    laminate = ctx["laminate"]
    abd = ctx["abd"]

    st.subheader("Editor de laminado")
    st.caption("Defina la secuencia desde la cara exterior hacia el plano medio; el sufijo «s» refleja el laminado.")

    c1, c2 = st.columns(2)
    with c1:
        st.selectbox(
            "Material del laminado",
            MATERIAL_KEYS,
            key="mat_sel",
            on_change=on_material_select_change,
        )
    with c2:
        st.selectbox("Criterio de falla", CRITERIA, key="criterion")

    st.text_input(
        "Secuencia de apilamiento (notación compacta)",
        key="lam_seq",
        help="Ejemplos: [0/90]s, [0/±45/90]s, [(±45)2/0/90]s, [90_2]s.",
    )
    c3, c4 = st.columns([2, 1])
    with c3:
        st.checkbox("Laminado simétrico (reflejar respecto al plano medio)", key="lam_sym")
    with c4:
        st.text_input("Espesor de lámina t [mm]", key="lam_t")

    if st.button("Aplicar secuencia", key="btn_apply_seq", width="stretch"):
        st.success("Secuencia interpretada y aplicada al laminado.")

    st.markdown(
        f"**Notación:** {laminate.compact_notation()} · "
        f"**n = {laminate.num_plies} láminas** · "
        f"**h = {fmt_num(laminate.total_thickness, 4)} mm**"
    )
    st.caption(f"Conteo por orientación: {_angle_counts(laminate)}")

    if abd is None:
        st.error("No fue posible ensamblar el laminado con la secuencia actual.")
        return

    st.markdown("#### Láminas del laminado")
    st.dataframe(_ply_table(abd), width="stretch", hide_index=True)
    render_ply_stiffnesses(abd)
