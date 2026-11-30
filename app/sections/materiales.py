# Implements: R1 y R4 (editor de materiales editable)
"""Vista de la base de materiales: propiedades elásticas y de resistencia."""

from __future__ import annotations

import streamlit as st

from components.formatting import fmt_num
from state import MATERIAL_KEYS, apply_material_preset, restore_material_preset


def _material_buttons() -> None:
    st.caption("Seleccione el material a editar. Los cambios se aplican automáticamente al laminado.")
    columns = st.columns(len(MATERIAL_KEYS))
    for column, key in zip(columns, MATERIAL_KEYS):
        with column:
            st.button(
                f"Editar {key}",
                key=f"btn_edit_{key}",
                on_click=apply_material_preset,
                args=(key,),
                width="stretch",
            )


def render(ctx) -> None:
    material = ctx["material"]
    st.subheader("Base de materiales")
    st.caption(
        "Propiedades de lámina unidireccional. Módulos E₁, E₂ y G₁₂ en GPa; "
        "resistencias en MPa; espesor de lámina en mm."
    )
    _material_buttons()
    st.markdown(f"**Material en edición:** {material.name}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input("E1 [GPa]", key="mat_E1", help="Módulo longitudinal E₁.")
        st.text_input("G12 [GPa]", key="mat_G12", help="Módulo de corte G₁₂.")
        st.text_input("Yt [MPa]", key="mat_Yt", help="Resistencia transversal a tracción Y.")
        st.text_input("S [MPa]", key="mat_S", help="Resistencia al corte S.")
    with c2:
        st.text_input("E2 [GPa]", key="mat_E2", help="Módulo transversal E₂.")
        st.text_input("ν12 (coef. de Poisson) [-]", key="mat_nu12", help="Coeficiente de Poisson ν₁₂.")
        st.text_input("Yc [MPa]", key="mat_Yc", help="Resistencia transversal a compresión Y′.")
    with c3:
        st.text_input("Espesor de lámina t [mm]", key="mat_t", help="Espesor nominal de la lámina.")
        st.text_input("F12* [-]", key="mat_f12", help="Coeficiente de interacción de Tsai-Wu (F12* = −0,5).")
        st.text_input("Xt [MPa]", key="mat_Xt", help="Resistencia longitudinal a tracción X.")
        st.text_input("Xc [MPa]", key="mat_Xc", help="Resistencia longitudinal a compresión X′.")

    nu12 = None
    nu21 = None
    delta = None
    try:
        nu12 = float(material.nu12)
        nu21 = material.nu21
        delta = 1.0 - nu12 * nu21
    except Exception:
        pass

    st.markdown(
        f"**ν21 derivado:** {fmt_num(nu21, 4) if nu21 is not None else '—'} · "
        f"**1 − ν12·ν21:** {fmt_num(delta, 6) if delta is not None else '—'}"
    )
    st.caption(
        "Las cinco resistencias (X, X′, Y, Y′, S) deben ingresarse juntas o dejarse todas vacías. "
        "Los módulos y el espesor deben ser estrictamente positivos."
    )

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Aplicar cambios", key="btn_apply_material", width="stretch"):
            st.success("Propiedades aplicadas al material en edición.")
    with b2:
        st.button(
            "Restaurar predefinido",
            key="btn_reset_material",
            on_click=restore_material_preset,
            args=(material.name,),
            width="stretch",
        )
