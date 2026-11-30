# Implements: R1 y R2 (cálculo de fuerzas, [ABD], {ε⁰, κ} y RF capa a capa)
"""Vista del módulo directo: cargas, matriz [ABD], deformaciones y factores de reserva."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.formatting import fmt_num
from components.matrices import render_abd_blocks
from components.tables import render_critical_plies, render_layer_table


def _strain_table(clt) -> pd.DataFrame:
    rows = [
        ("εx⁰ [×10⁻³]", clt.eps0[0] * 1000.0, 4),
        ("εy⁰ [×10⁻³]", clt.eps0[1] * 1000.0, 4),
        ("γxy⁰ [×10⁻³]", clt.eps0[2] * 1000.0, 4),
        ("κx [m⁻¹]", clt.kappa_m[0], 4),
        ("κy [m⁻¹]", clt.kappa_m[1], 4),
        ("κxy [m⁻¹]", clt.kappa_m[2], 4),
    ]
    return pd.DataFrame(
        [{"Magnitud": name, "Valor": fmt_num(value, decimals)} for name, value, decimals in rows]
    )


def render(ctx) -> None:
    st.subheader("Cálculo de fuerzas")
    st.caption(
        "Esfuerzos resultantes por unidad de ancho. 1 kN/m ≡ 1 N/mm y 1 N·m/m ≡ 1 N·mm/mm."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input("Nx [kN/m]", key="N_x")
        st.text_input("Mx [N·m/m]", key="M_x")
    with c2:
        st.text_input("Ny [kN/m]", key="N_y")
        st.text_input("My [N·m/m]", key="M_y")
    with c3:
        st.text_input("Nxy [kN/m]", key="N_xy")
        st.text_input("Mxy [N·m/m]", key="M_xy")

    if st.button("Calcular fuerzas", key="btn_calc", width="stretch"):
        st.success("Esfuerzos resultantes recalculados con la configuración actual.")

    clt = ctx["clt"]
    abd = ctx["abd"]
    failure = ctx["failure"]

    if clt is None or abd is None:
        st.error("No fue posible resolver el laminado con las cargas actuales.")
        return

    if clt.is_zero_load:
        st.info("Carga nula: {N} = {M} = 0. Las deformaciones, curvaturas y tensiones son nulas.")

    st.markdown("#### Deformaciones y curvaturas del plano medio")
    st.dataframe(_strain_table(clt), width="stretch", hide_index=True)

    render_abd_blocks(abd)

    st.markdown("#### Factor de reserva y lámina crítica")
    if failure is not None:
        render_critical_plies(failure)
    render_layer_table(clt, failure) if failure is not None else None

    if failure is not None and not failure.has_failure_data:
        st.caption("El material no posee resistencias: la tabla muestra tensiones sin RF.")
    if failure is not None and failure.r_fpf is not None:
        st.markdown(
            f"**Factor de reserva global:** RF = {fmt_num(failure.r_fpf, 4)} "
            f"({'resiste' if failure.r_fpf >= 1.0 else 'falla'})."
        )
