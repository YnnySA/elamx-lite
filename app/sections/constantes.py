# Implements: R1 y R2 (constantes de ingeniería efectivas)
"""Vista de constantes efectivas de membrana y de flexión."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.formatting import fmt_num


def _membrane_table(engineering) -> pd.DataFrame:
    wp = engineering.with_poisson
    wo = engineering.without_poisson
    rows = [
        ("Ex [GPa]", wp.Ex / 1000.0, wo.Ex / 1000.0, 2),
        ("Ey [GPa]", wp.Ey / 1000.0, wo.Ey / 1000.0, 2),
        ("Gxy [GPa]", wp.Gxy / 1000.0, wo.Gxy / 1000.0, 2),
        ("νxy (Poisson) [-]", wp.nuxy, wo.nuxy, 4),
    ]
    return pd.DataFrame(
        [
            {
                "Constante": name,
                "Con Poisson (a = A⁻¹)": fmt_num(value_wp, decimals),
                "Sin Poisson": fmt_num(value_wo, decimals),
            }
            for name, value_wp, value_wo, decimals in rows
        ]
    )


def _flexural_table(engineering) -> pd.DataFrame:
    wp = engineering.with_poisson
    wo = engineering.without_poisson
    rows = [
        ("Exf [GPa]", wp.Exf / 1000.0, wo.Exf / 1000.0, 2),
        ("Eyf [GPa]", wp.Eyf / 1000.0, wo.Eyf / 1000.0, 2),
        ("Gxyf [GPa]", wp.Gxyf / 1000.0, wo.Gxyf / 1000.0, 2),
        ("νxyf (Poisson) [-]", wp.nuxyf, wo.nuxyf, 4),
    ]
    return pd.DataFrame(
        [
            {
                "Constante": name,
                "Con Poisson (d = D⁻¹)": fmt_num(value_wp, decimals),
                "Sin Poisson": fmt_num(value_wo, decimals),
            }
            for name, value_wp, value_wo, decimals in rows
        ]
    )


def render(ctx) -> None:
    engineering = ctx["engineering"]
    st.subheader("Constantes de ingeniería efectivas")
    st.caption(
        "Propiedades efectivas de membrana y de flexión obtenidas de [ABD]⁻¹, con h el espesor total. "
        "Se emplea la matriz [D] completa, incluidos D16 y D26."
    )

    if engineering is None:
        st.error("No fue posible calcular las constantes efectivas del laminado actual.")
        return

    st.markdown(
        f"**Espesor total:** {fmt_num(engineering.total_thickness, 4)} mm · "
        f"**Laminado asimétrico:** {'sí' if engineering.is_asymmetric else 'no'}"
    )

    st.markdown("#### Propiedades de membrana")
    st.dataframe(_membrane_table(engineering), width="stretch", hide_index=True)
    st.markdown("#### Propiedades de flexión")
    st.dataframe(_flexural_table(engineering), width="stretch", hide_index=True)

    if engineering.warning_message:
        st.warning(engineering.warning_message)
