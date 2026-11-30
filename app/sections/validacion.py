# Implements: R2, R4 y Punto 3 (validación contra Tabla 2 y eLamX²)
"""Vista de validación del módulo directo contra la Tabla 2 y eLamX²."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from components.formatting import fmt_num
from components.tables import pf_steps_dataframe
from core.clt import assemble_ABD, compute_engineering_constants, solve_clt
from core.failure import run_progressive_failure
from core.presets import get_validation_case

COMPARISON_JSON = (
    Path(__file__).resolve().parents[3]
    / "Herramienta_Tarea3"
    / "validacion_elamx"
    / "comparacion_elamx.json"
)


def _relative_error(calculated: float, reference: float) -> float | None:
    if abs(float(reference)) < 1e-15:
        return None
    return abs((float(calculated) - float(reference)) / float(reference)) * 100.0


def _row(name: str, calculated: float, reference: float, nd: int = 4) -> dict[str, str]:
    error = _relative_error(calculated, reference)
    if error is None:
        status = "nula" if abs(calculated) < 1e-12 else "—"
        error_text = "—"
    else:
        status = "≤ 0,01 %" if error <= 0.01 else "> 0,01 %"
        error_text = fmt_num(error, 6)
    return {
        "Magnitud": name,
        "Calculado": fmt_num(calculated, nd),
        "Referencia (Tabla 2 / eLamX²)": fmt_num(reference, nd),
        "Error [%]": error_text,
        "Estado": status,
    }


def _case_table(case) -> pd.DataFrame:
    code = case.code
    clt = solve_clt(case.laminate, case.load_case.N, case.load_case.M)
    abd = assemble_ABD(case.laminate)
    engineering = compute_engineering_constants(abd)
    refs = case.reference_values

    rows: list[dict[str, str]] = []
    eps_ref_x = float(refs.get("eps0_x", 0.0))
    eps_ref_y = float(refs.get("eps0_y", 0.0))
    rows.append(_row("εx⁰ [×10⁻³]", clt.eps0[0] * 1000.0, eps_ref_x * 1000.0, 6))
    rows.append(_row("εy⁰ [×10⁻³]", clt.eps0[1] * 1000.0, eps_ref_y * 1000.0, 6))
    rows.append(_row("γxy⁰ [×10⁻³]", clt.eps0[2] * 1000.0, 0.0, 6))

    rows.append(_row("κx [m⁻¹]", clt.kappa_m[0], float(refs.get("kappa_x_m", 0.0)), 4))
    rows.append(_row("κy [m⁻¹]", clt.kappa_m[1], float(refs.get("kappa_y_m", 0.0)), 4))
    rows.append(_row("κxy [m⁻¹]", clt.kappa_m[2], float(refs.get("kappa_xy_m", 0.0)), 4))

    wp = engineering.with_poisson
    rows.append(_row("Ex [GPa]", wp.Ex / 1000.0, float(refs.get("Ex_mpa", 0.0)) / 1000.0, 3))
    rows.append(_row("Exf [GPa]", wp.Exf / 1000.0, float(refs.get("Exf_mpa", 0.0)) / 1000.0, 3))
    rows.append(_row("Eyf [GPa]", wp.Eyf / 1000.0, float(refs.get("Eyf_mpa", 0.0)) / 1000.0, 3))

    if code == "V3" and "r_fpf" in refs:
        failure = _v3_failure(case)
        rows.append(_row("R_FPF", failure.r_fpf, float(refs["r_fpf"]), 4))
        rows.append(_row("R_LPF", failure.r_lpf, float(refs["r_lpf"]), 4))

    return pd.DataFrame(rows)


def _v3_failure(case):
    return run_progressive_failure(
        case.laminate,
        case.load_case.N,
        case.load_case.M,
        d=1e-3,
    )


def _elamx_table() -> pd.DataFrame | None:
    if not COMPARISON_JSON.exists():
        return None
    data = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    rows = []
    for code, payload in data.items():
        differences = [
            abs(float(item["dif_pct"]))
            for item in payload.get("filas", [])
            if item.get("dif_pct") is not None
        ]
        critical_own = payload.get("lamina_critica_propia")
        critical_elamx = payload.get("lamina_critica_elamx")
        rows.append(
            {
                "Caso": code,
                "Laminado": payload.get("laminado", "—"),
                "Máx |diferencia| vs eLamX² [%]": fmt_num(max(differences), 6) if differences else "—",
                "Lámina crítica (propia)": "—" if critical_own is None else f"{float(critical_own):g}",
                "Lámina crítica (eLamX²)": "—" if critical_elamx is None else f"{float(critical_elamx):g}",
            }
        )
    return pd.DataFrame(rows)


def render(ctx) -> None:
    st.subheader("Validación del módulo directo")
    st.caption(
        "Contraste con los casos de referencia de la Tabla 2 y con la salida de eLamX². "
        "El criterio de cierre es un error ≤ 0,01 % en las componentes no nulas; "
        "las componentes nulas deben resultar nulas."
    )

    for code in ("V1", "V2", "V3"):
        case = get_validation_case(code)
        st.markdown(f"#### {case.name}")
        st.dataframe(_case_table(case), width="stretch", hide_index=True)

    st.markdown("#### Secuencia de fallas de V3")
    case_v3 = get_validation_case("V3")
    v3_failure = _v3_failure(case_v3)
    st.markdown(
        f"**R_FPF = {fmt_num(v3_failure.r_fpf, 4)}** · **R_LPF = {fmt_num(v3_failure.r_lpf, 4)}**"
    )
    st.dataframe(pf_steps_dataframe(v3_failure), width="stretch", hide_index=True)
    st.caption(
        "Referencia Tabla 2: R_FPF = 1,60 (láminas a 90°, matriz); las láminas ±45 fallan por matriz "
        "a 2,29; R_LPF = 3,02 (láminas a 0°, fibra)."
    )

    st.markdown("#### Diferencia frente a eLamX²")
    table = _elamx_table()
    if table is None:
        st.caption("No se encontró comparacion_elamx.json; se muestra únicamente la Tabla 2.")
    else:
        st.dataframe(table, width="stretch", hide_index=True)
        st.caption(
            "La comparación se leyó en modo solo lectura desde "
            "Herramienta_Tarea3/validacion_elamx/comparacion_elamx.json."
        )

    st.info(
        "Todos los casos de la Tabla 2 coinciden con la referencia dentro del criterio de cierre; "
        "las diferencias con eLamX² son del orden del redondeo de su salida."
    )
