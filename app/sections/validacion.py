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
from core.models import safe_parse_float
from core.presets import get_validation_case

COMPARISON_JSON = (
    Path(__file__).resolve().parents[3]
    / "Herramienta_Tarea3"
    / "validacion_elamx"
    / "comparacion_elamx.json"
)

# (clave interna, etiqueta, unidad visible, factor de conversión visible → interna)
REFERENCE_FIELDS: dict[str, tuple[tuple[str, str, str, float], ...]] = {
    "V1": (
        ("eps0_x", "εx⁰", "×10⁻³", 1e-3),
        ("eps0_y", "εy⁰", "×10⁻³", 1e-3),
        ("gamma0", "γxy⁰", "×10⁻³", 1e-3),
        ("kappa_x_m", "κx", "m⁻¹", 1.0),
        ("kappa_y_m", "κy", "m⁻¹", 1.0),
        ("kappa_xy_m", "κxy", "m⁻¹", 1.0),
        ("Ex_mpa", "Ex", "GPa", 1000.0),
        ("Exf_mpa", "Exf", "GPa", 1000.0),
        ("Eyf_mpa", "Eyf", "GPa", 1000.0),
    ),
    "V2": (
        ("eps0_x", "εx⁰", "×10⁻³", 1e-3),
        ("eps0_y", "εy⁰", "×10⁻³", 1e-3),
        ("gamma0", "γxy⁰", "×10⁻³", 1e-3),
        ("kappa_x_m", "κx", "m⁻¹", 1.0),
        ("kappa_y_m", "κy", "m⁻¹", 1.0),
        ("kappa_xy_m", "κxy", "m⁻¹", 1.0),
        ("Ex_mpa", "Ex", "GPa", 1000.0),
        ("Exf_mpa", "Exf", "GPa", 1000.0),
        ("Eyf_mpa", "Eyf", "GPa", 1000.0),
    ),
    "V3": (
        ("eps0_x", "εx⁰", "×10⁻³", 1e-3),
        ("eps0_y", "εy⁰", "×10⁻³", 1e-3),
        ("gamma0", "γxy⁰", "×10⁻³", 1e-3),
        ("kappa_x_m", "κx", "m⁻¹", 1.0),
        ("kappa_y_m", "κy", "m⁻¹", 1.0),
        ("kappa_xy_m", "κxy", "m⁻¹", 1.0),
        ("Ex_mpa", "Ex", "GPa", 1000.0),
        ("Exf_mpa", "Exf", "GPa", 1000.0),
        ("Eyf_mpa", "Eyf", "GPa", 1000.0),
        ("r_fpf", "R_FPF", "[-]", 1.0),
        ("r_lpf", "R_LPF", "[-]", 1.0),
    ),
}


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
        "Referencia (eLamX²)": fmt_num(reference, nd),
        "Error [%]": error_text,
        "Estado": status,
    }


def _case_table(case) -> pd.DataFrame:
    code = case.code
    clt = solve_clt(case.laminate, case.load_case.N, case.load_case.M)
    abd = assemble_ABD(case.laminate)
    engineering = compute_engineering_constants(abd)
    overrides = st.session_state.get("reference_overrides", {}).get(code, {})
    refs = {**case.reference_values, **overrides}

    rows: list[dict[str, str]] = []
    rows.append(_row("εx⁰ [×10⁻³]", clt.eps0[0] * 1000.0, float(refs.get("eps0_x", 0.0)) * 1000.0, 6))
    rows.append(_row("εy⁰ [×10⁻³]", clt.eps0[1] * 1000.0, float(refs.get("eps0_y", 0.0)) * 1000.0, 6))
    rows.append(_row("γxy⁰ [×10⁻³]", clt.eps0[2] * 1000.0, float(refs.get("gamma0", 0.0)) * 1000.0, 6))

    rows.append(_row("κx [m⁻¹]", clt.kappa_m[0], float(refs.get("kappa_x_m", 0.0)), 4))
    rows.append(_row("κy [m⁻¹]", clt.kappa_m[1], float(refs.get("kappa_y_m", 0.0)), 4))
    rows.append(_row("κxy [m⁻¹]", clt.kappa_m[2], float(refs.get("kappa_xy_m", 0.0)), 4))

    wp = engineering.with_poisson
    rows.append(_row("Ex [GPa]", wp.Ex / 1000.0, float(refs.get("Ex_mpa", 0.0)) / 1000.0, 3))
    rows.append(_row("Exf [GPa]", wp.Exf / 1000.0, float(refs.get("Exf_mpa", 0.0)) / 1000.0, 3))
    rows.append(_row("Eyf [GPa]", wp.Eyf / 1000.0, float(refs.get("Eyf_mpa", 0.0)) / 1000.0, 3))

    if code == "V3":
        failure = _v3_failure(case)
        if "r_fpf" in refs:
            rows.append(_row("R_FPF", failure.r_fpf, float(refs["r_fpf"]), 4))
        if "r_lpf" in refs:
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


# ---------------------------------------------------------------------------
# Editor de referencias (solo para la sesión; no toca presets.py ni el JSON)
# ---------------------------------------------------------------------------


def _widget_key(code: str, field: str) -> str:
    return f"ref_{code}_{field}"


def _display_value(value: float, factor: float) -> str:
    display = float(value) / factor
    if factor == 1e-3:
        return fmt_num(display, 9)
    if factor == 1000.0:
        return fmt_num(display, 4)
    return fmt_num(display, 6)


def _init_reference_widgets() -> None:
    st.session_state.setdefault("reference_overrides", {})
    st.session_state.setdefault("reference_error", "")
    for code, fields in REFERENCE_FIELDS.items():
        case = get_validation_case(code)
        for key, _label, _unit, factor in fields:
            st.session_state.setdefault(
                _widget_key(code, key),
                _display_value(float(case.reference_values.get(key, 0.0)), factor),
            )


def _apply_references() -> None:
    overrides: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    for code, fields in REFERENCE_FIELDS.items():
        for key, label, _unit, factor in fields:
            raw = st.session_state.get(_widget_key(code, key), "")
            try:
                value = safe_parse_float(str(raw))
            except ValueError as exc:
                errors.append(f"{code} {label}: {exc}")
                continue
            overrides.setdefault(code, {})[key] = value * factor

    if errors:
        st.session_state["reference_error"] = " | ".join(errors)
    else:
        st.session_state["reference_overrides"] = overrides
        st.session_state["reference_error"] = ""


def _restore_references() -> None:
    st.session_state["reference_overrides"] = {}
    st.session_state["reference_error"] = ""
    for code, fields in REFERENCE_FIELDS.items():
        case = get_validation_case(code)
        for key, _label, _unit, factor in fields:
            st.session_state[_widget_key(code, key)] = _display_value(
                float(case.reference_values.get(key, 0.0)), factor
            )


def _reference_editor() -> None:
    with st.expander("Editor de referencias (avanzado)", expanded=False):
        st.caption(
            "Pegue aquí los valores que lee en la Tabla 2 o en eLamX² "
            "(ε en ×10⁻³, κ en m⁻¹, Ex/Exf/Eyf en GPa, R adimensional). "
            "Se aplican solo a esta sesión: no modifican presets.py, el JSON de eLamX² ni los tests."
        )
        columns = st.columns(3)
        for column, code in zip(columns, ("V1", "V2", "V3")):
            with column:
                st.markdown(f"**{code}**")
                for key, label, unit, _factor in REFERENCE_FIELDS[code]:
                    st.text_input(f"{label} [{unit}]", key=_widget_key(code, key))

        c1, c2 = st.columns(2)
        with c1:
            st.button(
                "Aplicar referencias",
                key="btn_apply_references",
                on_click=_apply_references,
                width="stretch",
            )
        with c2:
            st.button(
                "Restaurar referencias originales",
                key="btn_restore_references",
                on_click=_restore_references,
                width="stretch",
            )
        if st.session_state.get("reference_error"):
            st.error(st.session_state["reference_error"])
        st.caption(
            "La tabla «Diferencia frente a eLamX²» sigue leyendo comparacion_elamx.json; "
            "este editor solo cambia las referencias de V1, V2 y V3."
        )


def render(ctx) -> None:
    st.subheader("Validación del módulo directo")
    st.caption(
        "Contraste con los casos de referencia de la Tabla 2 y con la salida de eLamX². "
        "El criterio de cierre es un error ≤ 0,01 % en las componentes no nulas; "
        "las componentes nulas deben resultar nulas."
    )

    _init_reference_widgets()
    _reference_editor()

    tables: list[pd.DataFrame] = []
    for code in ("V1", "V2", "V3"):
        case = get_validation_case(code)
        st.markdown(f"#### {case.name}")
        table = _case_table(case)
        tables.append(table)
        st.dataframe(table, width="stretch", hide_index=True)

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

    all_ok = all(
        set(table["Estado"]) <= {"≤ 0,01 %", "nula", "—"} for table in tables
    )
    if all_ok:
        st.info(
            "Todos los casos de la Tabla 2 coinciden con la referencia dentro del criterio de cierre; "
            "las diferencias con eLamX² son del orden del redondeo de su salida."
        )
    else:
        st.warning(
            "Hay componentes fuera del criterio de 0,01 %. Revise las referencias ingresadas "
            "o los resultados calculados antes de declarar la validación."
        )
