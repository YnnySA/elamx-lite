"""Pruebas de cumplimiento de la interfaz contra la consigna y la rúbrica.

Cubren los huecos detectados en la auditoría: caso inicial, los 11 casos por la
interfaz, los 10 campos, la Pregunta 5, la importación .elamx y la validación.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

pytestmark = [pytest.mark.spec, pytest.mark.usability]

ELAMX_LITE_DIR = Path(__file__).resolve().parents[2]
MAIN_PY = ELAMX_LITE_DIR / "app" / "main.py"
TAREA03_DIR = Path(__file__).resolve().parents[3]
V3_ELAMX = TAREA03_DIR / "Herramienta_Tarea3" / "validacion_elamx" / "V3.elamx"

REF_TABLA4_N_MIN: dict[int, int] = {
    1: 16,
    2: 12,
    3: 12,
    4: 12,
    5: 14,
    6: 10,
    7: 12,
    8: 16,
    9: 14,
    10: 10,
    11: 14,
}


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents).strip().lower()


def _collect_widgets(root: Any, *widget_attrs: str) -> list[Any]:
    if root is None:
        return []
    collected: list[Any] = []
    seen_widget_ids: set[int] = set()
    visited_blocks: set[int] = set()

    def _walk(block: Any) -> None:
        if block is None:
            return
        bid = id(block)
        if bid in visited_blocks:
            return
        visited_blocks.add(bid)
        for attr in widget_attrs:
            for w in getattr(block, attr, None) or []:
                wid = id(w)
                if wid not in seen_widget_ids:
                    seen_widget_ids.add(wid)
                    collected.append(w)
        for tab in getattr(block, "tabs", None) or []:
            _walk(tab)
        for exp in getattr(block, "expander", None) or []:
            _walk(exp)

    _walk(root)
    return collected


def _find_widget(collection: Any, *label_substrings: str, required: bool = True) -> Any:
    targets = [_norm(s) for s in label_substrings]
    for widget in collection:
        candidates = []
        for attr in ("label", "key", "placeholder"):
            val = getattr(widget, attr, None)
            if isinstance(val, str) and val:
                candidates.append(_norm(val))
        if hasattr(widget, "options") and isinstance(getattr(widget, "options"), (list, tuple)):
            for opt in widget.options:
                candidates.append(_norm(str(opt)))
        for cand in candidates:
            if any(t in cand for t in targets):
                return widget
    if required:
        available = [
            f"(label={getattr(w, 'label', None)!r}, key={getattr(w, 'key', None)!r})"
            for w in collection
        ]
        pytest.fail(
            f"No Streamlit widget matching {label_substrings!r}. Available: {available}"
        )
    return None


def _collect_block_text(
    block: Any,
    chunks: list[str],
    visited_blocks: set[int] | None = None,
) -> None:
    if block is None:
        return
    if visited_blocks is None:
        visited_blocks = set()
    bid = id(block)
    if bid in visited_blocks:
        return
    visited_blocks.add(bid)

    text_attrs = (
        "markdown",
        "header",
        "subheader",
        "title",
        "caption",
        "text",
        "info",
        "warning",
        "error",
        "success",
        "code",
        "json",
    )
    for attr in text_attrs:
        for elem in getattr(block, attr, None) or []:
            val = getattr(elem, "value", None)
            if val is not None:
                chunks.append(str(val))
    for metric in getattr(block, "metric", None) or []:
        lbl = getattr(metric, "label", "")
        val = getattr(metric, "value", "")
        delta = getattr(metric, "delta", "")
        chunks.append(f"{lbl} {val} {delta}")
    for widget_attr in (
        "button",
        "selectbox",
        "radio",
        "checkbox",
        "toggle",
        "number_input",
        "text_input",
        "text_area",
    ):
        for w in getattr(block, widget_attr, None) or []:
            lbl = getattr(w, "label", "")
            val = getattr(w, "value", "")
            if lbl:
                chunks.append(str(lbl))
            if val is not None and val != "":
                chunks.append(str(val))
            opts = getattr(w, "options", None)
            if opts:
                chunks.extend(str(o) for o in opts)
    for df_attr in ("dataframe", "table"):
        for df_elem in getattr(block, df_attr, None) or []:
            val = getattr(df_elem, "value", None)
            if val is not None:
                chunks.append(str(val))
    for tab in getattr(block, "tabs", None) or []:
        lbl = getattr(tab, "label", None)
        if lbl:
            chunks.append(str(lbl))
        _collect_block_text(tab, chunks, visited_blocks)
    for exp in getattr(block, "expander", None) or []:
        lbl = getattr(exp, "label", None)
        if lbl:
            chunks.append(str(lbl))
        _collect_block_text(exp, chunks, visited_blocks)


def _all_main_text(at: Any) -> str:
    chunks: list[str] = []
    target = getattr(at, "main", None)
    _collect_block_text(target if target is not None else at, chunks, set())
    return "\n".join(chunks)


def _preload_case(at: Any, case_token: str, *, select_tokens: tuple[str, ...]) -> None:
    sidebar_block = getattr(at, "sidebar", at)
    sidebar_buttons = _collect_widgets(sidebar_block, "button")
    btn = _find_widget(sidebar_buttons, case_token, required=False)
    if btn is not None:
        btn.click().run()
        assert not at.exception, f"Exception after clicking preload button for {case_token!r}: {at.exception}"
        return

    sidebar_selects = _collect_widgets(sidebar_block, "selectbox", "radio")
    sel = _find_widget(sidebar_selects, *select_tokens, required=True)
    target_norm = _norm(case_token)
    matching = [o for o in sel.options if target_norm in _norm(str(o))]
    assert matching, f"Expected option matching {case_token!r} in {sel.options}"
    sel.select(matching[0]).run()
    assert not at.exception, f"Exception after selecting {matching[0]!r}: {at.exception}"

    apply_btn = _find_widget(
        _collect_widgets(sidebar_block, "button"),
        "cargar",
        "aplicar",
        "precargar",
        required=False,
    )
    if apply_btn is not None:
        apply_btn.click().run()
        assert not at.exception, f"Exception after clicking preload apply button: {at.exception}"


@pytest.fixture
def app_runner():
    """Return a callable that runs app/main.py via Streamlit AppTest lazily."""
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as exc:
        pytest.fail(f"Cannot import streamlit.testing.v1.AppTest: {exc}")

    def _run(timeout: int = 60):
        if not MAIN_PY.exists():
            pytest.fail(f"Streamlit entry point does not exist: {MAIN_PY}")
        at = AppTest.from_file(str(MAIN_PY), default_timeout=timeout)
        at.run()
        assert not at.exception, f"Uncaught Streamlit exception on initial run: {at.exception}"
        return at

    return _run


def _click(at: Any, label: str) -> None:
    _find_widget(_collect_widgets(at, "button"), label).click().run()
    assert not at.exception


def _dataframes(at: Any) -> list[pd.DataFrame]:
    frames = []
    for element in at.dataframe:
        value = element.value
        if isinstance(value, pd.DataFrame):
            frames.append(value)
    return frames


def test_default_boot_has_group_case_loaded(app_runner) -> None:
    """Entregable §6: la herramienta abre con el caso del grupo ya cargado."""
    at = app_runner()
    text = _norm(_all_main_text(at))
    assert "250" in text, "El Caso 2 debe abrir con Nx = Ny = 250 kN/m."
    assert "1.1504" in text, "El Caso 2 debe mostrar R_FPF = 1,1504 al abrir."
    assert "12" in text, "El laminado inicial debe tener 12 láminas."
    assert not at.error


@pytest.mark.parametrize("case_id", list(range(1, 12)))
def test_all_11_tabla4_cases_through_ui(case_id: int, app_runner) -> None:
    """R3/Tabla 4: cada caso se precarga y resuelve desde la interfaz."""
    at = app_runner()
    _preload_case(at, f"caso {case_id}", select_tokens=("caso", "tabla 4", "precarga"))
    _click(at, "diseno inverso")

    n_metric = next(
        (metric for metric in at.metric if "laminas" in _norm(metric.label)),
        None,
    )
    assert n_metric is not None, f"Caso {case_id}: no se mostró el número de láminas."
    assert int(float(n_metric.value)) == REF_TABLA4_N_MIN[case_id]

    r_metrics = [
        metric for metric in at.metric if _norm(metric.label) == "r_fpf"
    ]
    assert r_metrics, f"Caso {case_id}: no se mostró R_FPF."
    assert float(r_metrics[-1].value) >= 1.0

    text = _norm(_all_main_text(at))
    for sequence in ("s1", "s2", "s3"):
        assert sequence in text, f"Caso {case_id}: falta la comparación {sequence.upper()}."


def test_ten_mandatory_fields_in_inverse_view(app_runner) -> None:
    """§2.4: los 10 campos obligatorios del laminado óptimo, con unidades SI."""
    at = app_runner()
    _preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))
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

    text = _norm(_all_main_text(at))
    for unit in ("gpa", "mm", "10−3", "m−1"):
        assert unit in text, f"Falta la unidad '{unit}' en los resultados."


def test_ten_mandatory_fields_in_progressive_failure_view(app_runner) -> None:
    at = app_runner()
    _preload_case(at, "v3", select_tokens=("validacion", "caso", "tabla 2"))
    _click(at, "fallo progresivo")

    text = _norm(_all_main_text(at))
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
    _preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))

    sequence = _find_widget(_collect_widgets(at, "text_input"), "secuencia")
    sequence.input("[0/90]s").run()
    _click(at, "aplicar secuencia")
    _click(at, "diseno inverso")

    _click(at, "comparar con laminado no balanceado")
    text = _norm(_all_main_text(at))
    assert "balanceado frente a no balanceado" in text
    assert "a16" in text and "a26" in text

    _click(at, "cargar laminado optimo")
    sequence = _find_widget(_collect_widgets(at, "text_input"), "secuencia")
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

    material = _find_widget(_collect_widgets(at, "selectbox"), "material del laminado")
    assert material.value == "Material A"
    sequence = _find_widget(_collect_widgets(at, "text_input"), "secuencia")
    assert sequence.value == "[0/±45/90]s"
    nx = _find_widget(_collect_widgets(at, "text_input"), "nx")
    assert nx.value == "200"

    text = _norm(_all_main_text(at))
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


def test_invalid_inputs_show_spanish_feedback(app_runner) -> None:
    at = app_runner()
    _preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))

    sequence = _find_widget(_collect_widgets(at, "text_input"), "secuencia")
    sequence.input("0//90").run()
    assert at.error
    assert not at.exception

    nx = _find_widget(_collect_widgets(at, "text_input"), "nx")
    nx.input("abc").run()
    assert at.error
    assert not at.exception


def test_missing_requirements_and_material_v_are_handled(app_runner) -> None:
    at = app_runner()
    _preload_case(at, "caso 2", select_tokens=("caso", "tabla 4", "precarga"))
    r_min = _find_widget(_collect_widgets(at, "text_input"), "r minimo")
    r_min.input("").run()
    _click(at, "diseno inverso")
    assert at.warning

    at_v = app_runner()
    _preload_case(at_v, "v1", select_tokens=("validacion", "caso", "tabla 2"))
    _click(at_v, "diseno inverso")
    assert at_v.warning
    assert not at_v.exception
