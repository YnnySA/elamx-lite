# Implements: R1, R2 y R4 (fallo progresivo automático y 10 campos)
"""Vista de fallo progresivo automático desde R_FPF hasta R_LPF."""

from __future__ import annotations

import streamlit as st

from components.tables import (
    direct_10_fields_dataframe,
    render_progressive_failure,
)
from core.failure import run_progressive_failure
from state import compute_fingerprint


def render(ctx) -> None:
    st.subheader("Fallo progresivo automático")
    st.caption(
        "Degradación progresiva con d = 10⁻³: al fallar por matriz se reducen E2 y G12 (ν12 = 0); "
        "al fallar por fibra se reducen E1, E2 y G12. Se detiene en la primera falla de fibra (R_LPF)."
    )

    laminate = ctx["laminate"]
    st.markdown(
        f"**Laminado:** {laminate.compact_notation()} · **n = {laminate.num_plies}** · "
        f"**criterio:** {ctx['criterion'].value}"
    )

    has_strengths = all(ply.material.has_strengths for ply in laminate.expanded_plies())
    if not has_strengths:
        st.info(
            "El material del laminado no posee resistencias definidas; "
            "no es posible ejecutar el fallo progresivo."
        )

    if st.button(
        "Ejecutar fallo progresivo",
        key="btn_pf",
        width="stretch",
        disabled=not has_strengths,
    ):
        try:
            result = run_progressive_failure(
                laminate,
                ctx["N"],
                ctx["M"],
                d=1e-3,
                criterion=ctx["criterion"],
            )
            st.session_state["pf_result"] = result
            st.session_state["pf_fingerprint"] = compute_fingerprint(ctx)
        except ValueError as exc:
            st.warning(f"No fue posible ejecutar el fallo progresivo: {exc}")

    result = st.session_state.get("pf_result")
    current_fingerprint = compute_fingerprint(ctx)
    if result is not None and st.session_state.get("pf_fingerprint") == current_fingerprint:
        render_progressive_failure(result)
    elif result is not None:
        st.info("Los insumos cambiaron desde el último cálculo. Vuelva a ejecutar el fallo progresivo.")

    st.markdown("---")
    st.dataframe(
        direct_10_fields_dataframe(ctx, result if st.session_state.get("pf_fingerprint") == current_fingerprint else None),
        width="stretch",
        hide_index=True,
    )
