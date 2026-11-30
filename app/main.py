# Implements: R1 (aplicación Streamlit estilo eLamX²) y R4 (flujo de trabajo)
"""Punto de entrada de eLamX² Lite: explorador lateral y espacio de trabajo por pestañas."""

from __future__ import annotations

import streamlit as st

from components.formatting import fmt_num
from core.elamx_io import export_elamx, load_elamx
from core.presets import get_validation_case
from sections import calculo, constantes, fallo, inverso, laminado, materiales, validacion
from state import (
    MATERIAL_KEYS,
    apply_material_preset,
    apply_preset_choice,
    build_context,
    current_load_case,
    init_state,
    load_project_into_state,
    preset_options,
)

st.set_page_config(
    page_title="eLamX² Lite — Diseño de laminados",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
        div[data-testid="stMetricValue"] {font-size: 1.25rem;}
        div[data-testid="stSidebar"] h3 {margin-top: 0.6rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _on_load_case() -> None:
    apply_preset_choice(st.session_state.get("preload_choice", ""))


def _render_sidebar(ctx) -> None:
    with st.sidebar:
        st.markdown("## eLamX² Lite")
        st.caption("Diseño de laminados · Tarea 3")

        st.markdown("### Materiales")
        st.caption("Base editable · Tabla 3")
        for key in MATERIAL_KEYS:
            st.button(
                key,
                key=f"sb_material_{key}",
                on_click=apply_material_preset,
                args=(key,),
                width="stretch",
            )

        st.markdown("### Laminados")
        laminate = ctx["laminate"]
        st.caption(
            f"Actual: {laminate.compact_notation()} · n = {laminate.num_plies} · "
            f"h = {fmt_num(laminate.total_thickness, 3)} mm"
        )
        for code in ("V1", "V2", "V3"):
            preset = get_validation_case(code).laminate
            st.caption(f"{code}: {preset.compact_notation()} · n = {preset.num_plies}")

        st.markdown("### Precarga de casos")
        st.selectbox(
            "Precarga rápida de casos (Tabla 2 y Tabla 4)",
            preset_options(),
            key="preload_choice",
        )
        st.button(
            "Cargar caso seleccionado",
            key="btn_load_case",
            on_click=_on_load_case,
            width="stretch",
        )
        if st.session_state.get("preload_msg"):
            st.info(st.session_state["preload_msg"])

        st.markdown("### Importar / Exportar .elamx")
        uploaded = st.file_uploader("Importar proyecto .elamx", type=["elamx"], key="elamx_upload")
        if uploaded is not None:
            upload_key = (uploaded.name, len(uploaded.getvalue()))
            if st.session_state.get("_upload_key") != upload_key:
                st.session_state["_upload_key"] = upload_key
                try:
                    st.session_state["import_msg"] = load_project_into_state(
                        load_elamx(uploaded.getvalue())
                    )
                except Exception as exc:  # noqa: BLE001 - mensaje de interfaz
                    st.session_state["import_msg"] = f"No se pudo importar el archivo: {exc}"
                st.rerun()
        if st.session_state.get("import_msg"):
            st.caption(st.session_state["import_msg"])

        try:
            xml = export_elamx([ctx["material"]], [ctx["laminate"]], [current_load_case()])
        except Exception:  # noqa: BLE001 - la exportación no debe romper la app
            xml = '<?xml version="1.0" encoding="utf-8"?><elamx version="1.0"></elamx>'
        st.download_button(
            "Exportar proyecto .elamx",
            data=xml,
            file_name="elamx_lite_proyecto.elamx",
            mime="application/xml",
            key="btn_export_elamx",
            width="stretch",
        )

        with st.expander("Guía rápida de uso", expanded=False):
            st.markdown(
                "1. Elija un material (Tabla 3) o edite sus propiedades.\n"
                "2. Defina la secuencia de apilamiento y el criterio de falla.\n"
                "3. Ingrese {N} y {M} en Cálculo de fuerzas.\n"
                "4. Revise [ABD], {ε⁰}, {κ} y los factores de reserva.\n"
                "5. Ejecute el fallo progresivo para obtener R_FPF y R_LPF.\n"
                "6. Cargue un caso de la Tabla 4 y ejecute el diseño inverso.\n"
                "7. Contraste los casos V1, V2 y V3 en la pestaña Validación."
            )


def main() -> None:
    _inject_css()
    init_state()
    ctx = build_context()
    st.session_state["ctx"] = ctx

    st.title("eLamX² Lite — Diseño de laminados")
    st.caption(
        "Teoría Clásica de Laminados, criterios de falla y diseño inverso · "
        "interfaz en español inspirada en eLamX²"
    )
    st.caption(
        f"Material: {ctx['material'].name} · "
        f"Nx = {fmt_num(ctx['N'][0], 2)} kN/m · Ny = {fmt_num(ctx['N'][1], 2)} kN/m · "
        f"Nxy = {fmt_num(ctx['N'][2], 2)} kN/m · "
        f"Mx = {fmt_num(ctx['M'][0], 2)} N·m/m · My = {fmt_num(ctx['M'][1], 2)} N·m/m · "
        f"Mxy = {fmt_num(ctx['M'][2], 2)} N·m/m"
    )

    _render_sidebar(ctx)

    for message in ctx["errors"]:
        st.error(message)
    if ctx["errors"]:
        st.caption("Se conserva el último valor válido para continuar el cálculo.")

    tabs = st.tabs(
        [
            "Materiales",
            "Laminado",
            "Cálculo de fuerzas",
            "Constantes de ingeniería",
            "Fallo progresivo",
            "Diseño inverso",
            "Validación (Tabla 2)",
        ]
    )
    with tabs[0]:
        materiales.render(ctx)
    with tabs[1]:
        laminado.render(ctx)
    with tabs[2]:
        calculo.render(ctx)
    with tabs[3]:
        constantes.render(ctx)
    with tabs[4]:
        fallo.render(ctx)
    with tabs[5]:
        inverso.render(ctx)
    with tabs[6]:
        validacion.render(ctx)


main()
