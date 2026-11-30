# Implements: R1
"""Componentes reutilizables de la interfaz Streamlit."""

from components.formatting import (
    ascii_layup,
    fmt_eps_milli,
    fmt_gpa,
    fmt_input,
    fmt_num,
    fmt_pct,
    fmt_sig,
    fmt_vec,
    matrix_df,
)
from components.matrices import render_abd_blocks, render_ply_stiffnesses
from components.tables import (
    direct_10_fields_dataframe,
    layer_faces_dataframe,
    pf_steps_dataframe,
    render_critical_plies,
    render_layer_table,
    render_mandatory_10_fields,
    render_progressive_failure,
)

__all__ = [
    "ascii_layup",
    "direct_10_fields_dataframe",
    "fmt_eps_milli",
    "fmt_gpa",
    "fmt_input",
    "fmt_num",
    "fmt_pct",
    "fmt_sig",
    "fmt_vec",
    "layer_faces_dataframe",
    "matrix_df",
    "pf_steps_dataframe",
    "render_abd_blocks",
    "render_critical_plies",
    "render_layer_table",
    "render_mandatory_10_fields",
    "render_ply_stiffnesses",
    "render_progressive_failure",
]
