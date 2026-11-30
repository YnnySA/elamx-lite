# Implements: R1 y R2 (visualización de [Q], [Q̄] y bloques [A]/[B]/[D])
"""Componentes de visualización de matrices del laminado."""

from __future__ import annotations

import streamlit as st

from components.formatting import fmt_num, matrix_df


def render_abd_blocks(abd) -> None:
    """Muestra [A], [B] y [D] diferenciados por bloques y la matriz [ABD] completa."""
    st.markdown("#### Matriz de rigidez [ABD]")
    col_a, col_b, col_d = st.columns(3)
    with col_a:
        st.caption("[A] — membrana  (N/mm)")
        st.dataframe(matrix_df(abd.A, ("x", "y", "s")), width="stretch")
    with col_b:
        st.caption("[B] — acoplamiento membrana-flexión  (N)")
        st.dataframe(matrix_df(abd.B, ("x", "y", "s")), width="stretch")
    with col_d:
        st.caption("[D] — flexión  (N·mm)")
        st.dataframe(matrix_df(abd.D, ("x", "y", "s")), width="stretch")

    with st.expander("Matriz [ABD] completa (6×6) e inversa [ABD]⁻¹", expanded=False):
        st.caption("[ABD] — filas {N, M}; columnas {ε⁰, κ}")
        st.dataframe(
            matrix_df(abd.ABD, ("Nx", "Ny", "Nxy", "Mx", "My", "Mxy")),
            width="stretch",
        )
        if abd.ABD_inv is not None:
            st.caption("[ABD]⁻¹")
            st.dataframe(
                matrix_df(abd.ABD_inv, ("εx⁰", "εy⁰", "γxy⁰", "κx", "κy", "κxy")),
                width="stretch",
            )

    if abd.is_asymmetric:
        st.warning(
            "Laminado asimétrico: [B] ≠ 0. Existe acoplamiento membrana-flexión; "
            "las deformaciones y curvaturas se obtienen resolviendo el sistema [ABD] completo."
        )


def render_ply_stiffnesses(abd) -> None:
    """Muestra [Q] y [Q̄]ₖ de cada lámina física (paso 1 del módulo directo)."""
    st.markdown("#### Matrices constitutivas por lámina")
    st.caption("[Q] en ejes materiales (1–2) y [Q̄]ₖ en ejes del laminado (x–y), en MPa.")
    for layer in abd.layers:
        title = f"Lámina {layer.ply_index} — θ = {fmt_num(layer.angle, 1)}° — t = {fmt_num(layer.thickness, 4)} mm"
        with st.expander(title, expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.caption("[Q] (MPa)")
                st.dataframe(matrix_df(layer.Q, ("1", "2", "6")), width="stretch")
            with c2:
                st.caption("[Q̄]ₖ (MPa)")
                st.dataframe(matrix_df(layer.Qbar, ("x", "y", "s")), width="stretch")
