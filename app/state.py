# Implements: R1 (explorador/estado), R2 (contexto CLT) y R4 (validación de entradas)
"""Estado de sesión, parseo seguro, precargas y construcción del contexto de cálculo."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import streamlit as st

from components.formatting import ascii_layup, fmt_input
from core.clt import (
    ABDResult,
    CLTResult,
    EngineeringConstants,
    assemble_ABD,
    compute_engineering_constants,
    solve_clt,
)
from core.failure import LaminateFailureResult, evaluate_laminate_failure
from core.models import (
    DesignRequirements,
    FailureCriterion,
    Laminate,
    LoadCase,
    Material,
    safe_parse_float,
)
from core.presets import (
    get_caso2_laminate,
    get_design_case,
    get_material_preset,
    get_preset_materials,
    get_validation_case,
)

MATERIAL_KEYS: tuple[str, ...] = ("Material A", "Material B", "Material V")
CRITERIA: tuple[str, ...] = ("Tsai-Wu", "Máxima Tensión", "Tsai-Hill")
PLACEHOLDER = "— Seleccionar caso —"

MATERIAL_FIELD_KEYS: tuple[str, ...] = (
    "mat_E1",
    "mat_E2",
    "mat_nu12",
    "mat_G12",
    "mat_Xt",
    "mat_Xc",
    "mat_Yt",
    "mat_Yc",
    "mat_S",
    "mat_f12",
    "mat_t",
)

LOAD_FIELD_KEYS: tuple[str, ...] = ("N_x", "N_y", "N_xy", "M_x", "M_y", "M_xy")


# ---------------------------------------------------------------------------
# Opciones de precarga (Tabla 2 y Tabla 4)
# ---------------------------------------------------------------------------


def preset_options() -> list[str]:
    """Construye las opciones del explorador de precarga rápida."""
    options = [PLACEHOLDER]
    for code in ("V1", "V2", "V3"):
        case = get_validation_case(code)
        options.append(f"Validación {code} — {case.laminate.compact_notation()} (Tabla 2)")
    for number in range(1, 12):
        case = get_design_case(number)
        load_type = case.load_type or case.name
        options.append(f"Caso {number} — {load_type} (Tabla 4)")
    return options


# ---------------------------------------------------------------------------
# Inicialización del estado
# ---------------------------------------------------------------------------


def _set_default(key: str, value: Any) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def material_fields(material: Material) -> dict[str, str]:
    """Convierte un Material del motor (MPa) a los campos de la interfaz (GPa/MPa)."""
    return {
        "mat_E1": fmt_input(material.E1 / 1000.0),
        "mat_E2": fmt_input(material.E2 / 1000.0),
        "mat_nu12": fmt_input(material.nu12),
        "mat_G12": fmt_input(material.G12 / 1000.0),
        "mat_Xt": "" if material.Xt is None else fmt_input(material.Xt),
        "mat_Xc": "" if material.Xc is None else fmt_input(material.Xc),
        "mat_Yt": "" if material.Yt is None else fmt_input(material.Yt),
        "mat_Yc": "" if material.Yc is None else fmt_input(material.Yc),
        "mat_S": "" if material.S is None else fmt_input(material.S),
        "mat_f12": fmt_input(material.f12_star),
        "mat_t": fmt_input(material.default_thickness),
    }


def apply_material_fields(material: Material) -> None:
    for key, value in material_fields(material).items():
        st.session_state[key] = value


def init_state() -> None:
    """Inicializa el espacio de trabajo con el Caso 2 (caso del informe) cargado."""
    materials = get_preset_materials()
    default_material = materials["Material B"]
    default_laminate = get_caso2_laminate()
    default_sequence = ascii_layup(default_laminate.compact_notation())

    _set_default("materials", materials)
    _set_default("mat_sel", "Material B")
    _set_default("lam_seq", default_sequence)
    _set_default("lam_sym", True)
    _set_default("lam_t", fmt_input(default_laminate.plies[0].thickness))
    _set_default("criterion", "Tsai-Wu")
    _set_default("N_x", "250")
    _set_default("N_y", "250")
    _set_default("N_xy", "0")
    _set_default("M_x", "0")
    _set_default("M_y", "0")
    _set_default("M_xy", "0")
    _set_default("req_rmin", "1.0")
    _set_default("req_eps0", "0.5")
    _set_default("req_kappa", "")
    _set_default("req_ex", "")
    _set_default("req_exf", "")
    _set_default("inv_nmin", 8)
    _set_default("inv_nmax", 40)
    _set_default("inv_balanced", True)
    _set_default("inv_maxconsec", 4)
    _set_default("preload_choice", PLACEHOLDER)
    _set_default("preload_msg", "")
    _set_default("import_msg", "")
    _set_default("pf_result", None)
    _set_default("pf_fingerprint", None)
    _set_default("inv_result", None)
    _set_default("inv_fingerprint", None)
    _set_default("unbal_result", None)
    _set_default("unbal_fingerprint", None)
    _set_default("last_valid_material", default_material)
    _set_default("last_valid_laminate", default_laminate)
    _set_default("last_valid_loads", (np.array([250.0, 250.0, 0.0]), np.zeros(3)))
    _set_default("_fingerprint", None)

    if not st.session_state.get("mat_E1"):
        apply_material_fields(default_material)


# ---------------------------------------------------------------------------
# Parseo de entradas (funciones puras, reutilizables en pruebas)
# ---------------------------------------------------------------------------


def _required(values: Mapping[str, Any], key: str, label: str) -> float:
    raw = values.get(key, "")
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"El campo '{label}' es obligatorio.")
    return safe_parse_float(str(raw))


def _optional(values: Mapping[str, Any], key: str, label: str) -> float | None:
    raw = values.get(key, "")
    if raw is None or str(raw).strip() == "":
        return None
    return safe_parse_float(str(raw))


def build_material(name: str, values: Mapping[str, Any]) -> Material:
    """Construye un Material desde los campos de la interfaz (GPa → MPa)."""
    e1 = _required(values, "mat_E1", "E1")
    e2 = _required(values, "mat_E2", "E2")
    nu12 = _required(values, "mat_nu12", "ν12")
    g12 = _required(values, "mat_G12", "G12")
    f12 = _required(values, "mat_f12", "F12*")
    thickness = _required(values, "mat_t", "t")

    if e1 <= 0.0:
        raise ValueError("El módulo E1 debe ser mayor que cero.")
    if e2 <= 0.0:
        raise ValueError("El módulo E2 debe ser mayor que cero.")
    if g12 <= 0.0:
        raise ValueError("El módulo G12 debe ser mayor que cero.")
    if thickness <= 0.0:
        raise ValueError("El espesor de lámina debe ser mayor que cero.")

    return Material(
        name=name,
        E1=e1 * 1000.0,
        E2=e2 * 1000.0,
        G12=g12 * 1000.0,
        nu12=nu12,
        Xt=_optional(values, "mat_Xt", "Xt"),
        Xc=_optional(values, "mat_Xc", "Xc"),
        Yt=_optional(values, "mat_Yt", "Yt"),
        Yc=_optional(values, "mat_Yc", "Yc"),
        S=_optional(values, "mat_S", "S"),
        f12_star=f12,
        default_thickness=thickness,
    )


def build_laminate(
    text: str,
    symmetric_flag: bool,
    thickness_raw: Any,
    material: Material,
    criterion: FailureCriterion,
) -> Laminate:
    """Interpreta la secuencia de apilamiento y construye el laminado expandible."""
    thickness = safe_parse_float(str(thickness_raw))
    if thickness <= 0.0:
        raise ValueError("El espesor de lámina debe ser mayor que cero.")
    base_plies, parsed_symmetric = Laminate.parse_layup_string(text, material, thickness, criterion)
    return Laminate(
        name="Laminado actual",
        plies=base_plies,
        symmetric=bool(parsed_symmetric or symmetric_flag),
    )


def build_load_vectors(values: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Lee {N, M} de la interfaz (kN/m ≡ N/mm; N·m/m ≡ N·mm/mm)."""
    n_vec = np.array(
        [
            _required(values, "N_x", "Nx"),
            _required(values, "N_y", "Ny"),
            _required(values, "N_xy", "Nxy"),
        ],
        dtype=float,
    )
    m_vec = np.array(
        [
            _required(values, "M_x", "Mx"),
            _required(values, "M_y", "My"),
            _required(values, "M_xy", "Mxy"),
        ],
        dtype=float,
    )
    return n_vec, m_vec


def build_requirements(values: Mapping[str, Any]) -> DesignRequirements:
    """Construye los requisitos de diseño desde los campos de la interfaz."""
    r_min = _required(values, "req_rmin", "R mínimo")
    eps_pct = _optional(values, "req_eps0", "máx |ε⁰|")
    kappa = _optional(values, "req_kappa", "máx |κ|")
    ex = _optional(values, "req_ex", "Ex mínimo")
    exf = _optional(values, "req_exf", "Exf mínimo")
    return DesignRequirements(
        r_min=r_min,
        max_eps0=(eps_pct / 100.0) if eps_pct is not None else None,
        max_kappa_m=kappa,
        min_ex_gpa=ex,
        min_exf_gpa=exf,
    )


# ---------------------------------------------------------------------------
# Aplicación de precargas
# ---------------------------------------------------------------------------


def _set_loads(N: tuple[float, float, float], M: tuple[float, float, float]) -> None:
    for key, value in zip(LOAD_FIELD_KEYS, (*N, *M)):
        st.session_state[key] = fmt_input(value)


def _set_requirements(requirements: DesignRequirements | None) -> None:
    req = requirements or DesignRequirements()
    st.session_state["req_rmin"] = fmt_input(req.r_min)
    st.session_state["req_eps0"] = "" if req.max_eps0 is None else fmt_input(req.max_eps0 * 100.0)
    st.session_state["req_kappa"] = "" if req.max_kappa_m is None else fmt_input(req.max_kappa_m)
    st.session_state["req_ex"] = "" if req.min_ex_gpa is None else fmt_input(req.min_ex_gpa)
    st.session_state["req_exf"] = "" if req.min_exf_gpa is None else fmt_input(req.min_exf_gpa)


def _clear_results() -> None:
    st.session_state["pf_result"] = None
    st.session_state["pf_fingerprint"] = None
    st.session_state["inv_result"] = None
    st.session_state["inv_fingerprint"] = None
    st.session_state["unbal_result"] = None
    st.session_state["unbal_fingerprint"] = None


def apply_material_preset(key: str) -> None:
    """Callback: carga un material de la Tabla 3 en el editor (conserva ediciones previas)."""
    materials = st.session_state.get("materials", {})
    material = materials.get(key) or get_material_preset(key)
    st.session_state["mat_sel"] = key
    apply_material_fields(material)
    st.session_state["lam_t"] = fmt_input(material.default_thickness)


def restore_material_preset(key: str) -> None:
    """Callback: restaura un material a sus valores canónicos de la Tabla 3."""
    material = get_material_preset(key)
    st.session_state["materials"][key] = material
    st.session_state["mat_sel"] = key
    apply_material_fields(material)
    st.session_state["lam_t"] = fmt_input(material.default_thickness)


def on_material_select_change() -> None:
    """Callback: al cambiar de material, sincroniza sus propiedades con el editor."""
    key = st.session_state.get("mat_sel", "Material B")
    material = st.session_state.get("materials", {}).get(key)
    if material is not None:
        apply_material_fields(material)
        st.session_state["lam_t"] = fmt_input(material.default_thickness)


def apply_preset_choice(choice: str) -> None:
    """Callback: aplica un caso de la Tabla 2 o de la Tabla 4 al espacio de trabajo."""
    text = (choice or "").strip()
    st.session_state["preload_msg"] = ""
    if not text or text == PLACEHOLDER:
        st.session_state["preload_msg"] = "Seleccione un caso de la Tabla 2 o de la Tabla 4."
        return

    if text.startswith("Validación V"):
        code = text.split()[1]
        case = get_validation_case(code)
        material = case.laminate.plies[0].material
        st.session_state["materials"][material.name] = material
        st.session_state["mat_sel"] = material.name
        apply_material_fields(material)
        st.session_state["lam_seq"] = ascii_layup(case.laminate.compact_notation())
        st.session_state["lam_sym"] = bool(case.laminate.symmetric)
        st.session_state["lam_t"] = fmt_input(case.laminate.plies[0].thickness)
        st.session_state["criterion"] = "Tsai-Wu"
        _set_loads(case.load_case.N, case.load_case.M)
        _set_requirements(None)
        _clear_results()
        st.session_state["preload_msg"] = f"{case.name} cargado."
        return

    if text.startswith("Caso "):
        number = int(text.split()[1])
        case = get_design_case(number)
        material = get_material_preset(case.material_name)
        st.session_state["materials"][material.name] = material
        st.session_state["mat_sel"] = material.name
        apply_material_fields(material)
        st.session_state["lam_t"] = fmt_input(material.default_thickness)
        st.session_state["criterion"] = "Tsai-Wu"
        _set_loads(case.N, case.M)
        _set_requirements(case.requirements)
        _clear_results()
        st.session_state["preload_msg"] = (
            f"Caso {number} cargado: {case.load_type}. Ejecute el diseño inverso para obtener el laminado."
        )
        return

    st.session_state["preload_msg"] = f"Opción de precarga no reconocida: '{text}'."


# ---------------------------------------------------------------------------
# Contexto de cálculo (una sola resolución CLT por rerun)
# ---------------------------------------------------------------------------


def _safe_criterion(raw: Any) -> FailureCriterion:
    try:
        return FailureCriterion.from_str(str(raw))
    except ValueError:
        return FailureCriterion.TSAI_WU


def build_context() -> dict[str, Any]:
    """Resuelve material, laminado, cargas, [ABD], {ε⁰, κ}, falla y constantes."""
    errors: list[str] = []

    criterion = _safe_criterion(st.session_state.get("criterion", "Tsai-Wu"))

    material_name = st.session_state.get("mat_sel", "Material B")
    try:
        material = build_material(material_name, st.session_state)
        st.session_state["materials"][material_name] = material
        st.session_state["last_valid_material"] = material
    except ValueError as exc:
        material = st.session_state["last_valid_material"]
        errors.append(f"Propiedades del material inválidas: {exc}")

    try:
        laminate = build_laminate(
            str(st.session_state.get("lam_seq", "")),
            bool(st.session_state.get("lam_sym", True)),
            st.session_state.get("lam_t", "0.15"),
            material,
            criterion,
        )
        st.session_state["last_valid_laminate"] = laminate
    except ValueError as exc:
        laminate = st.session_state["last_valid_laminate"]
        errors.append(f"Secuencia de apilamiento inválida: {exc}")

    try:
        N, M = build_load_vectors(st.session_state)
        st.session_state["last_valid_loads"] = (N, M)
    except ValueError as exc:
        N, M = st.session_state["last_valid_loads"]
        errors.append(f"Cargas inválidas: {exc}")

    abd: ABDResult | None = None
    clt: CLTResult | None = None
    failure: LaminateFailureResult | None = None
    engineering: EngineeringConstants | None = None

    try:
        abd = assemble_ABD(laminate)
        clt = solve_clt(laminate, N, M)
        failure = evaluate_laminate_failure(clt, laminate)
        try:
            engineering = compute_engineering_constants(abd)
        except ValueError as exc:
            errors.append(f"Constantes de ingeniería no disponibles: {exc}")
    except ValueError as exc:
        errors.append(f"No fue posible resolver el laminado: {exc}")

    return {
        "material": material,
        "laminate": laminate,
        "criterion": criterion,
        "N": N,
        "M": M,
        "abd": abd,
        "clt": clt,
        "failure": failure,
        "engineering": engineering,
        "errors": errors,
    }


def compute_fingerprint(ctx: Mapping[str, Any]) -> tuple:
    """Huella de los insumos para detectar resultados obsoletos del módulo directo."""
    material: Material = ctx["material"]
    laminate: Laminate = ctx["laminate"]
    criterion: FailureCriterion = ctx["criterion"]
    return (
        material.name,
        round(material.E1, 6),
        round(material.E2, 6),
        round(material.nu12, 9),
        round(material.G12, 6),
        laminate.compact_notation(),
        bool(laminate.symmetric),
        round(laminate.total_thickness, 9),
        tuple(round(float(x), 9) for x in ctx["N"]),
        tuple(round(float(x), 9) for x in ctx["M"]),
        criterion.value,
    )


CASE_FINGERPRINT_KEYS = ("req_rmin", "req_eps0", "req_kappa", "req_ex", "req_exf")


def compute_case_fingerprint(ctx: Mapping[str, Any]) -> tuple:
    """Huella de los insumos del módulo inverso (no depende del laminado del editor)."""
    material: Material = ctx["material"]
    criterion: FailureCriterion = ctx["criterion"]
    return (
        material.name,
        round(material.E1, 6),
        round(material.E2, 6),
        round(material.G12, 6),
        round(material.default_thickness, 9),
        tuple(round(float(x), 9) for x in ctx["N"]),
        tuple(round(float(x), 9) for x in ctx["M"]),
        criterion.value,
        tuple(str(st.session_state.get(key, "")) for key in CASE_FINGERPRINT_KEYS),
    )


# ---------------------------------------------------------------------------
# Importación / exportación .elamx
# ---------------------------------------------------------------------------


def load_project_into_state(data) -> str:
    """Carga el primer material, laminado y caso de un proyecto .elamx en la interfaz."""
    if not data.materials and not data.laminates:
        raise ValueError("El archivo .elamx no contiene materiales ni laminados.")

    laminate = data.laminates[0] if data.laminates else None
    if laminate is not None and laminate.plies:
        material = laminate.plies[0].material
    else:
        material = data.materials[0]
    st.session_state["materials"][material.name] = material
    st.session_state["mat_sel"] = material.name
    apply_material_fields(material)

    messages = [f"Material importado: {material.name}."]
    if laminate is not None:
        st.session_state["lam_seq"] = ascii_layup(laminate.compact_notation())
        st.session_state["lam_sym"] = bool(laminate.symmetric)
        st.session_state["lam_t"] = fmt_input(laminate.plies[0].thickness)
        messages.append(f"Laminado importado: {laminate.compact_notation()}.")
        thicknesses = {round(float(p.thickness), 9) for p in laminate.plies}
        if len(thicknesses) > 1:
            messages.append(
                "Aviso: el laminado importado usa espesores variables; el editor trabaja con un espesor uniforme."
            )
        material_names = {p.material.name for p in laminate.plies}
        if len(material_names) > 1:
            messages.append(
                "Aviso: el laminado importado usa materiales variables; el editor trabaja con un material uniforme."
            )
    if data.load_cases:
        case = data.load_cases[0]
        _set_loads(case.N, case.M)
        messages.append(f"Caso de carga importado: {case.name}.")
    _clear_results()
    return " ".join(messages)


def current_load_case() -> LoadCase:
    """Empaqueta las cargas actuales para exportarlas a .elamx."""
    ctx = st.session_state.get("ctx")
    if ctx is None:
        N, M = build_load_vectors(st.session_state)
    else:
        N, M = ctx["N"], ctx["M"]
    return LoadCase(
        name="Caso actual",
        N=(float(N[0]), float(N[1]), float(N[2])),
        M=(float(M[0]), float(M[1]), float(M[2])),
        load_type="Caso definido en eLamX² Lite",
        material_name=st.session_state.get("mat_sel", ""),
    )
