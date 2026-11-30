# Implements: R1, R3 y R4 (módulo inverso §2.3, análisis §5 y 10 campos)
"""Vista del módulo inverso de diseño de laminados."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.formatting import ascii_layup, fmt_input, fmt_num
from components.tables import render_mandatory_10_fields, render_progressive_failure
from core.inverse import (
    InverseDesignConfig,
    compare_balanced_vs_unbalanced,
    run_inverse_design,
)
from state import build_requirements, compute_case_fingerprint


def _requirements_inputs() -> None:
    st.markdown("#### Requisitos de diseño")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input("R mínimo (R_FPF ≥) [-]", key="req_rmin")
        st.text_input("Ex mínimo [GPa]", key="req_ex")
    with c2:
        st.text_input("máx |ε⁰| [%] (vacío = sin requisito)", key="req_eps0")
        st.text_input("Exf mínimo [GPa]", key="req_exf")
    with c3:
        st.text_input("máx |κ| [m⁻¹] (vacío = sin requisito)", key="req_kappa")

    st.markdown("#### Espacio de búsqueda")
    c4, c5, c6, c7 = st.columns(4)
    with c4:
        st.number_input(
            "n mínimo",
            min_value=8,
            max_value=100,
            step=2,
            key="inv_nmin",
        )
    with c5:
        st.number_input(
            "n máximo",
            min_value=8,
            max_value=200,
            step=2,
            key="inv_nmax",
        )
    with c6:
        st.number_input(
            "Máx. láminas consecutivas",
            min_value=1,
            max_value=12,
            step=1,
            key="inv_maxconsec",
        )
    with c7:
        st.checkbox("Laminado balanceado (±45 en pares)", key="inv_balanced")


def _build_config(ctx) -> InverseDesignConfig:
    requirements = build_requirements(st.session_state)
    n_min = int(st.session_state.get("inv_nmin", 8))
    n_max = int(st.session_state.get("inv_nmax", 40))
    if n_min % 2:
        n_min += 1
    if n_max % 2:
        n_max += 1
    n_max = max(n_min, n_max)
    return InverseDesignConfig(
        material=ctx["material"],
        N=tuple(float(x) for x in ctx["N"]),
        M=tuple(float(x) for x in ctx["M"]),
        requirements=requirements,
        n_min=n_min,
        n_max=n_max,
        balanced=bool(st.session_state.get("inv_balanced", True)),
        max_consecutive=int(st.session_state.get("inv_maxconsec", 4)),
        d=1e-3,
        criterion=ctx["criterion"],
        ply_thickness=None,
        include_analysis=True,
    )


def _cb_load_optimal() -> None:
    result = st.session_state.get("inv_result")
    if result is None or result.optimal is None:
        return
    optimal = result.optimal
    st.session_state["lam_seq"] = ascii_layup(optimal.laminate.compact_notation())
    st.session_state["lam_sym"] = True
    st.session_state["lam_t"] = fmt_input(optimal.total_thickness / optimal.n)


def _effective_properties_table(optimal) -> pd.DataFrame:
    rows = [
        ("Ex [GPa]", optimal.ex_gpa, 2),
        ("Ey [GPa]", optimal.ey_gpa, 2),
        ("Gxy [GPa]", optimal.gxy_gpa, 2),
        ("νxy (Poisson) [-]", optimal.nuxy, 4),
        ("Exf [GPa]", optimal.exf_gpa, 2),
        ("Eyf [GPa]", optimal.eyf_gpa, 2),
        ("Gxyf [GPa]", optimal.gxyf_gpa, 2),
        ("νxyf (Poisson) [-]", optimal.nuxyf, 4),
    ]
    return pd.DataFrame(
        [{"Constante": name, "Valor": fmt_num(value, decimals)} for name, value, decimals in rows]
    )


def _strains_table(optimal) -> pd.DataFrame:
    rows = [
        ("εx⁰ [×10⁻³]", optimal.clt_result.eps0[0] * 1000.0, 4),
        ("εy⁰ [×10⁻³]", optimal.clt_result.eps0[1] * 1000.0, 4),
        ("γxy⁰ [×10⁻³]", optimal.clt_result.eps0[2] * 1000.0, 4),
        ("κx [m⁻¹]", optimal.clt_result.kappa_m[0], 4),
        ("κy [m⁻¹]", optimal.clt_result.kappa_m[1], 4),
        ("κxy [m⁻¹]", optimal.clt_result.kappa_m[2], 4),
    ]
    return pd.DataFrame(
        [{"Magnitud": name, "Valor": fmt_num(value, decimals)} for name, value, decimals in rows]
    )


def _critical_plies_table(optimal) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Lámina": item.ply_index,
                "θ [°]": fmt_num(item.angle, 1),
                "Cara": "Superior" if item.critical_face == "sup" else "Inferior",
                "RF": fmt_num(item.rf, 4),
                "Modo": item.mode,
                "Submodo": item.submode,
            }
            for item in optimal.failure_result.critical_plies
        ]
    )


def _margins_table(governing) -> pd.DataFrame:
    rows = []
    for margin in governing.margins:
        factor = 100.0 if margin.unit == "%" else 1.0
        decimals = 2 if margin.unit == "%" else (2 if margin.unit == "GPa" else 4)
        rows.append(
            {
                "Requisito": margin.label,
                "Valor": fmt_num(float(margin.actual_value) * factor, decimals),
                "Límite": fmt_num(float(margin.limit_value) * factor, decimals),
                "Unidad": margin.unit,
                "Utilización": fmt_num(margin.utilization, 4),
                "Margen [%]": fmt_num(margin.margin_pct, 2),
                "Cumple": "Sí" if margin.satisfied else "No",
            }
        )
    return pd.DataFrame(rows)


def _n_summary_table(result) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "n": summary.n,
                "Evaluados": summary.evaluated,
                "Pasan resistencia": summary.passed_strength,
                "Pasan rigidez": summary.passed_stiffness,
                "Pasan todo": summary.passed_consecutive,
                "Mejor R_FPF": fmt_num(summary.best_r, 4),
                "Mejor notación": summary.best_notation,
            }
            for summary in result.n_summaries
        ]
    )


def _s1_s2_s3_table(result) -> pd.DataFrame:
    rows = []
    for entry in result.s1_s2_s3_comparison:
        critical = ", ".join(str(c.ply_index) for c in entry.critical_plies)
        rows.append(
            {
                "Secuencia": entry.seq_type,
                "Notación": entry.notation,
                "Ex [GPa]": fmt_num(entry.ex_gpa, 2),
                "Exf [GPa]": fmt_num(entry.exf_gpa, 2),
                "R_FPF": fmt_num(entry.r_fpf, 4),
                "Lámina crítica": critical,
                "Máx. consecutivas": entry.max_consecutive,
                "Factible": "Sí" if entry.is_feasible else "No",
            }
        )
    return pd.DataFrame(rows)


def _render_optimal(result, ctx) -> None:
    optimal = result.optimal
    assert optimal is not None

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("N.º de láminas n", str(optimal.n))
    c2.metric("Espesor h [mm]", fmt_num(optimal.total_thickness, 3))
    c3.metric("R_FPF", fmt_num(optimal.r_fpf, 4))
    c4.metric("R_LPF", fmt_num(optimal.r_lpf, 4))
    c5.metric("Ex [GPa]", fmt_num(optimal.ex_gpa, 2))
    c6.metric("Exf [GPa]", fmt_num(optimal.exf_gpa, 2))

    t_ply = optimal.total_thickness / optimal.n
    st.markdown(f"**Secuencia óptima:** {optimal.laminate.compact_notation()}")
    st.markdown(
        f"**n = {optimal.n} láminas** · **h = {fmt_num(optimal.total_thickness, 3)} mm** · "
        f"**t = {fmt_num(t_ply, 2)} mm** · secuencia base {optimal.seq_type}"
    )
    n0, np45, nn45, n90 = optimal.counts_detailed
    st.caption(
        f"Conteos: n0 = {n0}, n+45 = {np45}, n−45 = {nn45}, n90 = {n90}; "
        f"máximo de consecutivas = {optimal.max_consecutive}; "
        f"redistribución del Paso 5: {'sí' if optimal.was_redistributed else 'no'}."
    )

    if result.governing_requirement is not None:
        st.markdown("#### Requisito gobernante y márgenes (Pregunta 1)")
        st.caption(result.governing_requirement.summary_text)
        st.dataframe(_margins_table(result.governing_requirement), width="stretch", hide_index=True)

    st.markdown("#### Propiedades efectivas")
    st.dataframe(_effective_properties_table(optimal), width="stretch", hide_index=True)

    st.markdown("#### Deformaciones y curvaturas del plano medio")
    st.dataframe(_strains_table(optimal), width="stretch", hide_index=True)

    st.markdown(f"#### Láminas críticas empatadas ({len(optimal.failure_result.critical_plies)})")
    st.dataframe(_critical_plies_table(optimal), width="stretch", hide_index=True)

    if optimal.progressive_failure is not None:
        st.markdown("#### Fallo progresivo del laminado óptimo")
        render_progressive_failure(optimal.progressive_failure)

    st.markdown("#### Barrido por número de láminas")
    st.dataframe(_n_summary_table(result), width="stretch", hide_index=True)
    st.caption(
        f"Laminados factibles con el número mínimo de láminas (n = {optimal.n}): "
        f"{len(result.feasible_at_n_min)} (Pregunta 4)."
    )

    if result.s1_s2_s3_comparison:
        st.markdown("#### Comparación de las secuencias S1, S2 y S3 (Pregunta 3)")
        st.dataframe(_s1_s2_s3_table(result), width="stretch", hide_index=True)
        st.caption(
            "Las tres secuencias comparten conteos y por tanto [A]; cambian el orden de los bloques, "
            "por lo que [D], Exf, {κ}, R_FPF y la lámina crítica sí varían."
        )

    qi = result.quasi_isotropic_comparison
    if qi is not None:
        st.markdown("#### Comparación con el laminado cuasi-isótropo (Pregunta 2)")
        st.markdown(
            f"**Cuasi-isótropo:** {qi.qi_notation} · n_QI = {qi.n_qi} · "
            f"h_QI = {fmt_num(qi.h_qi_mm, 3)} mm · R_FPF_QI = {fmt_num(qi.r_fpf_qi, 4)} · "
            f"R_LPF_QI = {fmt_num(qi.r_lpf_qi, 4)}"
        )
        st.markdown(
            f"**Ahorro:** {qi.savings_plies if qi.savings_plies is not None else '—'} láminas · "
            f"{fmt_num(qi.savings_thickness_mm, 3)} mm · "
            f"{fmt_num(qi.savings_pct, 2)} %"
        )
        st.caption(qi.message)

    if result.mandatory_10_fields is not None:
        render_mandatory_10_fields(result.mandatory_10_fields)

    st.markdown("---")
    b1, b2 = st.columns(2)
    with b1:
        st.button(
            "Cargar laminado óptimo en el editor",
            key="btn_load_optimal",
            on_click=_cb_load_optimal,
            width="stretch",
        )
    with b2:
        compare_clicked = st.button(
            "Comparar con laminado no balanceado (Pregunta 5)",
            key="btn_unbalanced",
            width="stretch",
        )
    if compare_clicked:
        try:
            comparison = compare_balanced_vs_unbalanced(_build_config(ctx))
            st.session_state["unbal_result"] = comparison
            st.session_state["unbal_fingerprint"] = compute_case_fingerprint(ctx)
        except ValueError as exc:
            st.warning(f"No fue posible comparar con el laminado no balanceado: {exc}")

    comparison = st.session_state.get("unbal_result")
    if comparison is not None and st.session_state.get("unbal_fingerprint") == compute_case_fingerprint(ctx):
        st.markdown("#### Balanceado frente a no balanceado (Pregunta 5)")
        rows = [
            {
                "Diseño": "Balanceado",
                "n": comparison.n_balanced,
                "A16 [N/mm]": fmt_num(comparison.A16_balanced, 4),
                "A26 [N/mm]": fmt_num(comparison.A26_balanced, 4),
                "γxy⁰ uniaxial": fmt_num(comparison.gamma_xy0_uniaxial_balanced, 4),
            },
            {
                "Diseño": "Sin restricción de balance",
                "n": comparison.n_unbalanced,
                "A16 [N/mm]": fmt_num(comparison.A16_unbalanced, 4),
                "A26 [N/mm]": fmt_num(comparison.A26_unbalanced, 4),
                "γxy⁰ uniaxial": fmt_num(comparison.gamma_xy0_uniaxial_unbalanced, 4),
            },
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(comparison.summary_text)


def render(ctx) -> None:
    st.subheader("Diseño inverso de laminados")
    st.caption(
        "Búsqueda sistemática de laminados simétricos y balanceados con n = 8, 10, 12, … "
        "Orientaciones {0, +45, −45, 90}; mínimo 10 % por familia; máximo 4 láminas consecutivas "
        "contando a través del plano medio."
    )

    _requirements_inputs()

    if st.button("Ejecutar diseño inverso", key="btn_inverse", width="stretch"):
        try:
            config = _build_config(ctx)
            with st.spinner("Recorriendo el espacio de diseño…"):
                result = run_inverse_design(config)
            st.session_state["inv_result"] = result
            st.session_state["inv_config"] = config
            st.session_state["inv_fingerprint"] = compute_case_fingerprint(ctx)
        except ValueError as exc:
            st.warning(f"No fue posible ejecutar el diseño inverso: {exc}")

    result = st.session_state.get("inv_result")
    if result is None:
        st.info("Configure los requisitos y presione «Ejecutar diseño inverso» para obtener el laminado óptimo.")
        return

    if st.session_state.get("inv_fingerprint") != compute_case_fingerprint(ctx):
        st.warning(
            "Los insumos (material, cargas, criterio o requisitos) cambiaron desde este cálculo. "
            "Vuelva a ejecutar el diseño inverso para actualizar el resultado."
        )

    if not result.feasible or result.optimal is None:
        st.warning(result.message)
        st.markdown("#### Barrido por número de láminas")
        st.dataframe(_n_summary_table(result), width="stretch", hide_index=True)
        return

    _render_optimal(result, ctx)
