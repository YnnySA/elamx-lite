"""Resilient UI discovery & opaque-box contract helpers for E2E tests.

IMPORTANT: Zero top-level imports of `streamlit`, `core.*`, or `components.*`
so `pytest --collect-only` succeeds before `app/` exists.
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

_MISSING = object()


def normalize_text(text: str) -> str:
    """Lowercase, strip accents, and collapse whitespace for resilient Spanish matching."""
    nfkd = unicodedata.normalize("NFKD", text or "")
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents).strip().lower()


def collect_widgets(root: Any, *widget_attrs: str) -> list[Any]:
    """Recursively collect Streamlit AppTest widgets across root, tabs, and expanders without duplicates."""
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


def find_widget(collection: Any, *label_substrings: str, required: bool = True) -> Any:
    """Find first widget in a Streamlit AppTest element sequence matching any substring."""
    targets = [normalize_text(s) for s in label_substrings]
    for widget in collection:
        candidates = []
        for attr in ("label", "key", "placeholder"):
            val = getattr(widget, attr, None)
            if isinstance(val, str) and val:
                candidates.append(normalize_text(val))
        if hasattr(widget, "options") and isinstance(getattr(widget, "options"), (list, tuple)):
            for opt in widget.options:
                candidates.append(normalize_text(str(opt)))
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


def find_tab(at: Any, *title_substrings: str, required: bool = True) -> Any:
    """Find a Streamlit tab element by normalized label substring."""
    targets = [normalize_text(s) for s in title_substrings]
    tabs = getattr(at, "tabs", [])
    for tab in tabs:
        label = normalize_text(str(getattr(tab, "label", "")))
        if any(t in label for t in targets):
            return tab
    if required:
        labels = [getattr(t, "label", None) for t in tabs]
        pytest.fail(f"No Streamlit tab matching {title_substrings!r}. Available: {labels}")
    return None


def _collect_block_text(
    block: Any,
    chunks: list[str],
    visited_blocks: set[int] | None = None,
    *,
    include_inputs: bool = True,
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
        elems = getattr(block, attr, None) or []
        for elem in elems:
            val = getattr(elem, "value", None)
            if val is not None:
                chunks.append(str(val))
    for metric in getattr(block, "metric", None) or []:
        lbl = getattr(metric, "label", "")
        val = getattr(metric, "value", "")
        delta = getattr(metric, "delta", "")
        chunks.append(f"{lbl} {val} {delta}")
    if include_inputs:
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
        if include_inputs:
            lbl = getattr(tab, "label", None)
            if lbl:
                chunks.append(str(lbl))
        _collect_block_text(tab, chunks, visited_blocks, include_inputs=include_inputs)
    for exp in getattr(block, "expander", None) or []:
        if include_inputs:
            lbl = getattr(exp, "label", None)
            if lbl:
                chunks.append(str(lbl))
        _collect_block_text(exp, chunks, visited_blocks, include_inputs=include_inputs)


def all_visible_text(at: Any) -> str:
    """Aggregate all visible text across main area, tabs, expanders, tables, and sidebar."""
    chunks: list[str] = []
    visited_blocks: set[int] = set()
    _collect_block_text(at, chunks, visited_blocks)
    if hasattr(at, "sidebar"):
        _collect_block_text(at.sidebar, chunks, visited_blocks)
    return "\n".join(chunks)


def all_main_text(at: Any) -> str:
    """Aggregate visible text in the main workspace area ONLY (excluding at.sidebar)."""
    chunks: list[str] = []
    target = getattr(at, "main", None)
    _collect_block_text(target if target is not None else at, chunks, set())
    return "\n".join(chunks)


def all_main_output_text(at: Any) -> str:
    """Aggregate computed/displayed output text in at.main ONLY (excluding input widgets and at.sidebar)."""
    chunks: list[str] = []
    target = getattr(at, "main", None)
    _collect_block_text(
        target if target is not None else at,
        chunks,
        set(),
        include_inputs=False,
    )
    return "\n".join(chunks)


def all_widget_labels(at: Any) -> list[str]:
    """Return deduplicated list of labels on tabs and interactive widgets across main and sidebar."""
    labels: list[str] = []
    seen_tab_ids: set[int] = set()
    visited_blocks: set[int] = set()

    def _collect_tab_labels(block: Any) -> None:
        if block is None:
            return
        bid = id(block)
        if bid in visited_blocks:
            return
        visited_blocks.add(bid)
        for tab in getattr(block, "tabs", None) or []:
            tid = id(tab)
            if tid not in seen_tab_ids:
                seen_tab_ids.add(tid)
                lbl = getattr(tab, "label", None)
                if lbl:
                    labels.append(str(lbl))
            _collect_tab_labels(tab)
        for exp in getattr(block, "expander", None) or []:
            _collect_tab_labels(exp)

    _collect_tab_labels(at)
    _collect_tab_labels(getattr(at, "sidebar", None))

    widget_attrs = (
        "button",
        "selectbox",
        "radio",
        "checkbox",
        "toggle",
        "number_input",
        "text_input",
        "text_area",
    )
    widgets = collect_widgets(at, *widget_attrs)
    seen_ids = {id(w) for w in widgets}
    for w in collect_widgets(getattr(at, "sidebar", None), *widget_attrs):
        if id(w) not in seen_ids:
            seen_ids.add(id(w))
            widgets.append(w)

    for w in widgets:
        lbl = getattr(w, "label", None)
        if lbl:
            labels.append(str(lbl))
    return labels


def preload_case(at: Any, case_token: str, *, select_tokens: tuple[str, ...]) -> None:
    """Preload a preset case/validation/material from the sidebar via button or selectbox (required)."""
    sidebar_block = getattr(at, "sidebar", at)
    sidebar_buttons = collect_widgets(sidebar_block, "button")
    btn = find_widget(sidebar_buttons, case_token, required=False)
    if btn is not None:
        btn.click().run()
        assert not at.exception, f"Exception after clicking preload button for {case_token!r}: {at.exception}"
        return

    sidebar_selects = collect_widgets(sidebar_block, "selectbox", "radio")
    sel = find_widget(sidebar_selects, *select_tokens, required=True)
    target_norm = normalize_text(case_token)
    matching = [o for o in sel.options if target_norm in normalize_text(str(o))]
    assert matching, f"Expected option matching {case_token!r} in {sel.options}"
    sel.select(matching[0]).run()
    assert not at.exception, f"Exception after selecting {matching[0]!r}: {at.exception}"

    apply_btn = find_widget(
        collect_widgets(sidebar_block, "button"),
        "cargar",
        "aplicar",
        "precargar",
        required=False,
    )
    if apply_btn is not None:
        apply_btn.click().run()
        assert not at.exception, f"Exception after clicking preload apply button: {at.exception}"


# --- Contract Adapter Helpers (Opaque-Box Resolution) ---


def parse_layup(
    core_models: Any,
    text: str,
    material: Any,
    thickness: float,
    criterion: Any,
) -> tuple[list[Any], bool]:
    """Resolve module-level parse_layup_string or Laminate.parse_layup_string."""
    fn = getattr(core_models, "parse_layup_string", None)
    if not callable(fn):
        lam_cls = getattr(core_models, "Laminate", None)
        fn = getattr(lam_cls, "parse_layup_string", None)
    if not callable(fn):
        pytest.fail("Neither core.models.parse_layup_string nor Laminate.parse_layup_string is callable")
    return fn(text, material, thickness, criterion)


def get_ply_rf(ply_res: Any) -> float | None:
    """Return reserve factor from PlyFailureResult regardless of .rf vs .rf_min attribute name."""
    if hasattr(ply_res, "rf"):
        return ply_res.rf
    if hasattr(ply_res, "rf_min"):
        return ply_res.rf_min
    pytest.fail(f"PlyFailureResult {ply_res!r} exposes neither .rf nor .rf_min")


def _extract_mapping_or_getter(mod: Any, dict_names: tuple[str, ...], getter_names: tuple[str, ...]):
    for dname in dict_names:
        obj = getattr(mod, dname, None)
        if callable(obj):
            return obj()
        if isinstance(obj, Mapping):
            return obj
    for gname in getter_names:
        fn = getattr(mod, gname, None)
        if callable(fn):
            return fn
    return None


def fetch_preset_material(core_presets: Any, key: str) -> Any:
    """Fetch preset Material A, B, or V via core.presets without assuming private names."""
    getter_names = (
        "get_material_preset",
        "get_preset_material",
        "get_preset_materials",
        "get_materials",
        "get_material",
    )
    dict_names = ("PRESET_MATERIALS", "MATERIALS", "MATERIALES", "TABLA3_MATERIALS")

    container = None
    for gname in getter_names:
        fn = getattr(core_presets, gname, None)
        if callable(fn):
            container = fn
            break
    if container is None:
        container = _extract_mapping_or_getter(core_presets, dict_names, ())

    if callable(container):
        for cand in (key, f"Material {key}"):
            try:
                return container(cand)
            except (KeyError, ValueError):
                continue
            except TypeError:
                container = container()
                break
        else:
            container = _extract_mapping_or_getter(core_presets, dict_names, ())
    if isinstance(container, Mapping):
        candidates = (
            key,
            f"Material {key}",
            f"material_{key.lower()}",
            f"MAT_{key}",
        )
        for cand in candidates:
            if cand in container:
                return container[cand]
        for k, v in container.items():
            norm_k = normalize_text(str(k))
            if norm_k.startswith(f"material {key.lower()}") or norm_k == key.lower():
                return v
    pytest.fail(f"Could not resolve preset material '{key}' from core.presets")


def fetch_validation_case(core_presets: Any, key: str) -> Any:
    """Fetch preset validation case V1, V2, or V3 via core.presets."""
    container = _extract_mapping_or_getter(
        core_presets,
        ("VALIDATION_CASES", "PRESET_VALIDATION_CASES", "CASOS_VALIDACION", "TABLA2_CASES"),
        ("get_validation_cases", "get_validation_case"),
    )
    if callable(container):
        try:
            return container(key)
        except (KeyError, ValueError):
            container = _extract_mapping_or_getter(
                core_presets,
                ("VALIDATION_CASES", "PRESET_VALIDATION_CASES", "CASOS_VALIDACION", "TABLA2_CASES"),
                (),
            )
        except TypeError:
            container = container()
    if isinstance(container, Mapping):
        for cand in (key, key.upper(), f"Caso {key}", f"Validación {key}"):
            if cand in container:
                return container[cand]
        for k, v in container.items():
            if key.lower() in normalize_text(str(k)):
                return v
    pytest.fail(f"Could not resolve validation case '{key}' from core.presets")


def fetch_design_case(core_presets: Any, case_num: int) -> Any:
    """Fetch preset Tabla 4 design case 1..11 via core.presets."""
    container = _extract_mapping_or_getter(
        core_presets,
        ("DESIGN_CASES", "PRESET_DESIGN_CASES", "TABLA4_CASES", "CASOS_TABLA4", "CASES"),
        ("get_design_cases", "get_design_case", "get_tabla4_cases"),
    )
    if callable(container):
        try:
            return container(case_num)
        except (KeyError, ValueError):
            container = _extract_mapping_or_getter(
                core_presets,
                ("DESIGN_CASES", "PRESET_DESIGN_CASES", "TABLA4_CASES", "CASOS_TABLA4", "CASES"),
                (),
            )
        except TypeError:
            container = container()
    if isinstance(container, Mapping):
        for cand in (case_num, str(case_num), f"Caso {case_num}", f"Caso_{case_num}", f"Grupo {case_num}"):
            if cand in container:
                return container[cand]
        pat = re.compile(rf"(?:(?:caso|grupo)[\s_:.-]*)?{case_num}(?:\b.*)?")
        for k, v in container.items():
            if pat.fullmatch(normalize_text(str(k))):
                return v
    if isinstance(container, (list, tuple)) and 1 <= case_num <= len(container):
        return container[case_num - 1]
    pytest.fail(f"Could not resolve Tabla 4 design case {case_num} from core.presets")


def extract_case_field(case_obj: Any, *names: str, default: Any = None, required: bool = False) -> Any:
    """Extract a field from a preset case object or its nested load_case."""
    containers = [case_obj]
    if isinstance(case_obj, Mapping) and case_obj.get("load_case") is not None:
        containers.append(case_obj["load_case"])
    elif getattr(case_obj, "load_case", None) is not None:
        containers.append(getattr(case_obj, "load_case"))

    for obj in containers:
        for name in names:
            if isinstance(obj, Mapping) and name in obj:
                val = obj[name]
                if not required or val is not None:
                    return val
            if hasattr(obj, name):
                val = getattr(obj, name)
                if not required or val is not None:
                    return val

    if required:
        pytest.fail(f"Required field(s) {names!r} not found or None on case object {case_obj!r}")
    return default


def get_kappa_m(clt_result: Any) -> np.ndarray:
    """Return curvatures in m^-1 regardless of whether result exposes kappa_m or kappa (1/mm)."""
    km = getattr(clt_result, "kappa_m", None)
    if km is not None:
        return np.asarray(km, dtype=float)
    k = getattr(clt_result, "kappa", None)
    if k is not None:
        return np.asarray(k, dtype=float) * 1000.0
    pytest.fail(f"CLTResult {clt_result!r} exposes neither non-None kappa_m nor kappa")


def get_eng_block(eng_constants: Any, with_poisson: bool = True) -> Any:
    """Return membrane/flexural constants object for with/without Poisson."""
    attr = "with_poisson" if with_poisson else "without_poisson"
    blk = getattr(eng_constants, attr, None)
    if blk is not None:
        return blk
    if with_poisson and hasattr(eng_constants, "Ex"):
        return eng_constants
    pytest.fail(f"EngineeringConstants {eng_constants!r} lacks '{attr}' block")


# --- Resilient M2 Inverse-Design Adapters ---


def get_attr_or_key(obj: Any, *names: str, required: bool = True, default: Any = _MISSING) -> Any:
    """Resolve an attribute or Mapping key across dataclass/dict M2 structures."""
    if obj is not None:
        for name in names:
            if isinstance(obj, Mapping) and name in obj and obj[name] is not None:
                return obj[name]
            if hasattr(obj, name):
                val = getattr(obj, name)
                if val is not None:
                    return val
    if required:
        pytest.fail(f"None of {names!r} found (non-None) on {obj!r}")
    return None if default is _MISSING else default


def list_summary_ns(n_summaries: Any) -> list[int]:
    """Return list of ply counts n from n_summaries (list/sequence or dict keyed by n)."""
    if isinstance(n_summaries, Mapping):
        ns = []
        for k, v in n_summaries.items():
            n_val = get_attr_or_key(v, "n", "num_plies", "n_plies", required=False)
            ns.append(int(n_val) if n_val is not None else int(k))
        return ns
    return [int(get_attr_or_key(s, "n", "num_plies", "n_plies")) for s in n_summaries]


def find_n_summary(n_summaries: Any, target_n: int) -> Any:
    """Find the summary entry for target_n across list or dict n_summaries."""
    if isinstance(n_summaries, Mapping):
        if target_n in n_summaries:
            return n_summaries[target_n]
        if str(target_n) in n_summaries:
            return n_summaries[str(target_n)]
        items = n_summaries.values()
    else:
        items = n_summaries
    for s in items:
        if get_attr_or_key(s, "n", "num_plies", "n_plies", required=False) == target_n:
            return s
    pytest.fail(f"No summary entry for n={target_n} in {n_summaries!r}")


_SUMMARY_ALIASES: dict[str, tuple[str, ...]] = {
    "n": ("n", "num_plies", "n_plies"),
    "evaluated_count": ("evaluated_count", "evaluated", "total_evaluated", "candidates_evaluated"),
    "pass_resistance_count": ("pass_resistance_count", "pass_r_count", "passed_resistance", "passed_strength"),
    "pass_stiffness_count": ("pass_stiffness_count", "passed_stiffness", "pass_rigidez_count", "pass_rigidez"),
    "pass_all_count": ("pass_all_count", "passed_consecutive", "passed_all", "pass_paso5_count"),
    "best_r": ("best_r", "best_r_fpf", "max_r", "max_r_fpf"),
}


def summary_field(summary: Any, canonical: str) -> Any:
    """Extract a canonical field from an N-summary entry with alias support."""
    aliases = _SUMMARY_ALIASES.get(canonical, (canonical,))
    return get_attr_or_key(summary, *aliases, required=True)


def extract_qi_metrics(qi: Any) -> dict[str, Any]:
    """Normalize quasi_isotropic_comparison (dict or dataclass) into canonical keys."""
    if qi is None:
        pytest.fail("quasi_isotropic_comparison is None")
    return {
        "n_qi": get_attr_or_key(qi, "n_qi", "n", "plies_qi"),
        "h_qi": get_attr_or_key(qi, "h_qi", "thickness_qi", "h_mm", "h_qi_mm"),
        "r_fpf_qi": get_attr_or_key(qi, "r_fpf_qi", "r_fpf", "rf_qi"),
        "r_lpf_qi": get_attr_or_key(qi, "r_lpf_qi", "r_lpf"),
        "saved_plies": get_attr_or_key(qi, "saved_plies", "plies_saved", "ahorro_laminas", "savings_plies"),
        "saved_thickness_mm": get_attr_or_key(
            qi, "saved_thickness_mm", "thickness_saved_mm", "saved_h_mm", "savings_thickness_mm"
        ),
        "saved_pct": get_attr_or_key(qi, "saved_pct", "saving_pct", "ahorro_pct", "savings_pct"),
    }


def unwrap_s1_s2_s3(comp: Any) -> list[Any]:
    """Normalize s1_s2_s3_comparison into an ordered 3-element list [S1, S2, S3]."""
    if comp is None:
        pytest.fail("s1_s2_s3_comparison is None")
    if isinstance(comp, Mapping):
        if all(k in comp for k in ("S1", "S2", "S3")):
            return [comp["S1"], comp["S2"], comp["S3"]]
        if all(k in comp for k in ("s1", "s2", "s3")):
            return [comp["s1"], comp["s2"], comp["s3"]]
        if len(comp) == 3:
            return list(comp.values())
        pytest.fail(f"Unexpected s1_s2_s3_comparison mapping keys: {list(comp.keys())}")
    items = list(comp)
    if len(items) != 3:
        pytest.fail(f"Expected 3 entries in s1_s2_s3_comparison, got {len(items)}")
    return items


def count_mandatory_10_fields(fields: Any) -> int:
    """Validate non-empty mandatory_10_fields (Mapping, Sequence, or dataclass) and return count."""
    if fields is None:
        pytest.fail("mandatory_10_fields is None")
    if isinstance(fields, Mapping):
        assert all(v is not None and v != "" for v in fields.values()), (
            f"Empty/None value in mandatory_10_fields: {fields!r}"
        )
        return len(fields)
    if dataclasses.is_dataclass(fields) and not isinstance(fields, type):
        # Los 10 campos obligatorios de §2.4. La dataclass puede añadir auxiliares
        # (ply_order_angles, ratio_lpf_fpf, progressive_failure) que no cuentan.
        canonical = (
            "compact_notation",
            "num_plies",
            "total_thickness_mm",
            "effective_properties",
            "eps0",
            "kappa_m",
            "r_fpf",
            "critical_plies",
            "r_lpf",
            "progressive_failure_steps",
        )
        names = {f.name for f in dataclasses.fields(fields)}
        selected = [c for c in canonical if c in names] if set(canonical) <= names else sorted(names)
        for name in selected:
            val = getattr(fields, name)
            assert val is not None and val != "", f"Empty/None mandatory field {name!r}"
        return len(selected)
    if isinstance(fields, Sequence) and not isinstance(fields, (str, bytes)):
        assert all(v is not None and v != "" for v in fields), (
            f"Empty/None value in mandatory_10_fields sequence: {fields!r}"
        )
        return len(fields)
    if hasattr(fields, "__len__"):
        return len(fields)
    pytest.fail(f"Unsupported mandatory_10_fields type: {type(fields).__name__}")


def get_candidate_critical_plies(cand: Any) -> list[Any]:
    """Extract tied critical plies from an InverseDesign candidate."""
    cp = get_attr_or_key(cand, "critical_plies", required=False)
    if cp is not None:
        return list(cp)
    fail_res = get_attr_or_key(cand, "failure_result", "fpf_result", required=False)
    if fail_res is not None:
        cp = get_attr_or_key(fail_res, "critical_plies", required=False)
        if cp is not None:
            return list(cp)
    pf = get_attr_or_key(cand, "progressive_failure", "lpf_result", required=False)
    if pf is not None:
        steps = get_attr_or_key(pf, "steps", required=False)
        if steps:
            fp = get_attr_or_key(steps[0], "failed_plies", "critical_plies", required=False)
            if fp is not None:
                return list(fp)
    pytest.fail(f"Could not extract critical_plies from candidate {cand!r}")


def get_candidate_pf_steps(cand: Any) -> list[Any]:
    """Extract progressive failure steps from an InverseDesign candidate."""
    pf = get_attr_or_key(cand, "progressive_failure", "lpf_result", required=False)
    if pf is not None:
        steps = get_attr_or_key(pf, "steps", required=True)
        return list(steps)
    steps = get_attr_or_key(cand, "pf_steps", "lpf_steps", "steps", required=False)
    if steps is not None:
        return list(steps)
    pytest.fail(f"Could not extract progressive failure steps from candidate {cand!r}")
