"""Pruebas de cumplimiento de la interfaz contra la consigna y la rúbrica.

Cubren los huecos detectados en la auditoría: caso inicial, los 11 casos por la
interfaz, los 10 campos, la Pregunta 5, la importación .elamx y la validación.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tests.e2e._ui_helpers import (
    all_main_text,
    collect_widgets,
    find_widget,
    normalize_text,
    preload_case,
)
from tests.e2e.conftest import REF_TABLA4_N_MIN

pytestmark = [pytest.mark.tier3, pytest.mark.ui, pytest.mark.spec]

TAREA03_DIR = Path(__file__).resolve().parents[3]
V3_ELAMX = TAREA03_DIR / "Herramienta_Tarea3" / "validacion_elamx" / "V3.elamx"


def _click(at, label: str) -> None:
    find_widget(collect_widgets(at, "button"), label).click().run()
    assert not at.exception


def _dataframes(at) -> list[pd.DataFrame]:
    frames = []
    for element in at.dataframe:
        value = element.value
        if isinstance(value, pd.DataFrame):
            frames.append(value)
    return frames


def test_default_boot_has_group_case_loaded(app_runner) -> None:
    """Entregable §6: la herramienta abre con el caso del grupo ya cargado."""
    at = app_runner()
    text = normalize_text(all_main_text(at))
    assert "250" in text, "El Caso 2 debe abrir con Nx = Ny = 250 kN/m."
    assert "1.1504" in text, "El Caso 2 debe mostrar R_FPF = 1,1504 al abrir."
    assert "12" in text, "El laminado inicial debe tener 12 láminas."
    assert not at.error


@pytest.mark.parametrize("case_id", list(range(1, 12)))
def test_all_11_tabla4_cases_through_ui(case_id: int, app_runner) -> None:
    """R3/Tabla 4: cada caso se precarga y resuelve desde la interfaz."""
    at = app_runner()
    preload_case(at, f"caso {case_id}", select_tokens=("caso", "tabla 4", "precarga"))
    _click(at, "diseno inverso")

    n_metric = next(
        (metric for metric in at.metric if "laminas" in normalize_text(metric.label)),
        None,
    )
    assert n_metric is not None, f"Caso {case_id}: no se mostró el número de láminas."
    assert int(float(n_metric.value)) == REF_TABLA4_N_MIN[case_id]

    r_metrics = [
        metric for metric in at.metric if normalize_text(metric.label) == "r_fpf"
    ]
    assert r_metrics, f"Caso {case_id}: no se mostró R_FPF."
    assert float(r_metrics[-1].value) >= 1.0

    text = normalize_text(all_main_text(at))
    for sequence in ("s1", "s2", "s3"):
        assert sequence in text, f"Caso {case_id}: falta la comparación {sequence.upper()}."


def test_ten_mandatory_fields_in_inverse_view(app_runner) -> None:
    """§2.4: los 10 campos obligatorios del laminado óptimo, con unidades SI."""
    at = app_runner()
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))
    _click(at, "diseno inverso")

    tables = [
        frame
        for frame in _dataframes(at)
        if "Campo" in frame.columns and "Valor" in frame.columns and len(frame) == 10
    ]
    assert tables, "No se encontró la tabla de los 10 campos."
    labels = [str(value) for value in tables[-1]["Campo"]]
    for number in range(1, 11):
        assert any(label.startswith(f"{number}.") for label in labels), f"Falta el campo {number}."

    text = normalize_text(all_main_text(at))
    for unit in ("gpa", "mm", "10−3", "m−1"):
        assert unit in text, f"Falta la unidad '{unit}' en los resultados."


def test_ten_mandatory_fields_in_progressive_failure_view(app_runner) -> None:
    at = app_runner()
    preload_case(at, "v3", select_tokens=("validacion", "caso", "tabla 2"))
    _click(at, "fallo progresivo")

    text = normalize_text(all_main_text(at))
    assert "1.5984" in text and "3.0184" in text
    tables = [
        frame
        for frame in _dataframes(at)
        if "Campo" in frame.columns and "Valor" in frame.columns and len(frame) == 10
    ]
    assert tables
    labels = [str(value) for value in tables[-1]["Campo"]]
    assert any(label.startswith("9.") for label in labels)
    assert any(label.startswith("10.") for label in labels)


def test_question5_comparison_and_load_optimal(app_runner) -> None:
    """Pregunta 5 y acción de cargar el óptimo en el editor (regresión)."""
    at = app_runner()
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))

    sequence = find_widget(collect_widgets(at, "text_input"), "secuencia")
    sequence.input("[0/90]s").run()
    _click(at, "aplicar secuencia")
    _click(at, "diseno inverso")

    _click(at, "comparar con laminado no balanceado")
    text = normalize_text(all_main_text(at))
    assert "balanceado frente a no balanceado" in text
    assert "a16" in text and "a26" in text

    _click(at, "cargar laminado optimo")
    sequence = find_widget(collect_widgets(at, "text_input"), "secuencia")
    assert sequence.value.replace("₂", "2") == "[(±45)2/0/90]s"
    assert not at.exception


def test_elamx_import_updates_workspace(app_runner) -> None:
    """Importación real de V3.elamx por el file_uploader de la interfaz."""
    assert V3_ELAMX.exists(), f"Falta el archivo de referencia: {V3_ELAMX}"
    at = app_runner()
    at.file_uploader[0].set_value(
        ("V3.elamx", V3_ELAMX.read_bytes(), "application/xml")
    ).run()
    assert not at.exception

    material = find_widget(collect_widgets(at, "selectbox"), "material del laminado")
    assert material.value == "Material A"
    sequence = find_widget(collect_widgets(at, "text_input"), "secuencia")
    assert sequence.value == "[0/±45/90]s"
    nx = find_widget(collect_widgets(at, "text_input"), "nx")
    assert nx.value == "200"

    text = normalize_text(all_main_text(at))
    assert "1.5984" in text
    assert at.download_button, "Falta el control de exportación .elamx."


def test_validation_tab_matches_tabla2_and_elamx(app_runner) -> None:
    """Punto 3: la pestaña Validación muestra errores ≤0,01 % y la tabla eLamX²."""
    at = app_runner()
    frames = _dataframes(at)

    validation_tables = [
        frame
        for frame in frames
        if "Magnitud" in frame.columns and "Estado" in frame.columns
    ]
    assert len(validation_tables) == 3, "Deben mostrarse V1, V2 y V3."
    for frame in validation_tables:
        statuses = {str(value) for value in frame["Estado"]}
        assert "≤ 0,01 %" in statuses
        assert statuses <= {"≤ 0,01 %", "nula", "—"}

    elamx_tables = [
        frame
        for frame in frames
        if any("diferencia" in str(column).lower() for column in frame.columns)
    ]
    assert len(elamx_tables) == 1
    assert len(elamx_tables[0]) == 4
    assert set(elamx_tables[0]["Caso"]) == {"V1", "V2", "V3", "Caso2"}


def test_validation_relative_error_formula() -> None:
    from sections.validacion import _relative_error

    assert _relative_error(100.0, 100.0) == pytest.approx(0.0)
    assert _relative_error(101.0, 100.0) == pytest.approx(1.0)
    assert _relative_error(0.0, 0.0) is None
    assert _relative_error(1.0, 0.0) is None


def test_reference_editor_applies_and_restores(app_runner) -> None:
    """El editor de referencias permite pegar valores de eLamX² y restaurar."""
    at = app_runner()
    ex = find_widget(collect_widgets(at, "text_input"), "ref_v1_ex_mpa")
    ex.input("80").run()
    find_widget(collect_widgets(at, "button"), "aplicar referencias").click().run()

    frame = next(
        frame
        for frame in _dataframes(at)
        if "Magnitud" in frame.columns and "Estado" in frame.columns
    )
    row = frame[frame["Magnitud"] == "Ex [GPa]"].iloc[0]
    assert row.iloc[2] == "80.000"
    assert row.iloc[4] == "> 0,01 %"
    assert at.warning

    find_widget(collect_widgets(at, "button"), "restaurar referencias").click().run()
    frame = next(
        frame
        for frame in _dataframes(at)
        if "Magnitud" in frame.columns and "Estado" in frame.columns
    )
    row = frame[frame["Magnitud"] == "Ex [GPa]"].iloc[0]
    assert row.iloc[2] == "84.311"
    assert row.iloc[4] == "≤ 0,01 %"


def test_invalid_inputs_show_spanish_feedback(app_runner) -> None:
    at = app_runner()
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))

    sequence = find_widget(collect_widgets(at, "text_input"), "secuencia")
    sequence.input("0//90").run()
    assert at.error
    assert not at.exception

    nx = find_widget(collect_widgets(at, "text_input"), "nx")
    nx.input("abc").run()
    assert at.error
    assert not at.exception


def test_missing_requirements_and_material_v_are_handled(app_runner) -> None:
    at = app_runner()
    preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))
    r_min = find_widget(collect_widgets(at, "text_input"), "r minimo")
    r_min.input("").run()
    _click(at, "diseno inverso")
    assert at.warning

    at_v = app_runner()
    preload_case(at_v, "v1", select_tokens=("validacion", "caso", "tabla 2"))
    _click(at_v, "diseno inverso")
    assert at_v.warning
    assert not at_v.exception
