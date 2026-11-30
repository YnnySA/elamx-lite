# Implements: specs/presets.md
"""Datos predefinidos de materiales (Tabla 3), validación (Tabla 2) y casos (Tabla 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType

from .models import (
    DesignRequirements,
    FailureCriterion,
    Laminate,
    LoadCase,
    Material,
    Ply,
)


@dataclass(frozen=True)
class ValidationCase:
    """Caso de validación contra eLamX² y Tabla 2 de la consigna."""

    code: str
    name: str
    laminate: Laminate
    load_case: LoadCase
    reference_values: dict[str, float] = field(default_factory=dict)


def _build_material_a() -> Material:
    return Material(
        name="Material A",
        E1=140000.0,
        E2=10000.0,
        nu12=0.30,
        G12=5000.0,
        Xt=1500.0,
        Xc=1200.0,
        Yt=50.0,
        Yc=200.0,
        S=70.0,
        f12_star=-0.5,
        default_thickness=0.15,
        description="CFRP UD (Tabla 3)",
    )


def _build_material_b() -> Material:
    return Material(
        name="Material B",
        E1=40000.0,
        E2=10000.0,
        nu12=0.28,
        G12=4000.0,
        Xt=1000.0,
        Xc=700.0,
        Yt=40.0,
        Yc=140.0,
        S=60.0,
        f12_star=-0.5,
        default_thickness=0.25,
        description="GFRP UD (Tabla 3)",
    )


def _build_material_v() -> Material:
    return Material(
        name="Material V",
        E1=160000.0,
        E2=8000.0,
        nu12=0.30,
        G12=4500.0,
        Xt=None,
        Xc=None,
        Yt=None,
        Yc=None,
        S=None,
        f12_star=-0.5,
        default_thickness=0.20,
        description="Validación V1 y V2 (sin resistencias, Tabla 2)",
    )


def get_preset_materials() -> dict[str, Material]:
    """Retorna copias frescas de los materiales predefinidos (Tabla 3 y Validación)."""
    return {
        "Material A": _build_material_a(),
        "Material B": _build_material_b(),
        "Material V": _build_material_v(),
    }


MATERIALS: MappingProxyType[str, Material] = MappingProxyType(get_preset_materials())


def get_material_preset(key: str) -> Material:
    """Obtiene una instancia fresca de un material predefinido por clave o alias."""
    norm = key.strip().lower()
    aliases = {
        "a": _build_material_a,
        "material a": _build_material_a,
        "material a (cfrp ud)": _build_material_a,
        "cfrp ud": _build_material_a,
        "b": _build_material_b,
        "material b": _build_material_b,
        "material b (gfrp ud)": _build_material_b,
        "gfrp ud": _build_material_b,
        "v": _build_material_v,
        "material v": _build_material_v,
        "validación v1 y v2": _build_material_v,
        "validacion v1 y v2": _build_material_v,
    }
    factory = aliases.get(norm)
    if factory is None:
        raise KeyError(f"Material predefinido desconocido: '{key}'.")
    return factory()


def get_validation_cases() -> dict[str, ValidationCase]:
    """Retorna los casos de validación V1, V2 y V3 de la Tabla 2."""
    mat_v = _build_material_v()
    mat_a = _build_material_a()

    v1_lam = Laminate(
        name="V1 [0/90]s",
        plies=[
            Ply(0.0, 0.20, mat_v, FailureCriterion.TSAI_WU),
            Ply(90.0, 0.20, mat_v, FailureCriterion.TSAI_WU),
        ],
        symmetric=True,
    )
    v1_load = LoadCase(
        name="Carga V1 (Nx=100 kN/m)",
        N=(100.0, 0.0, 0.0),
        M=(0.0, 0.0, 0.0),
        load_type="Tracción uniaxial",
        material_name="Material V",
    )

    v2_lam = Laminate(
        name="V2 [0/45/-45]s",
        plies=[
            Ply(0.0, 0.20, mat_v, FailureCriterion.TSAI_WU),
            Ply(45.0, 0.20, mat_v, FailureCriterion.TSAI_WU),
            Ply(-45.0, 0.20, mat_v, FailureCriterion.TSAI_WU),
        ],
        symmetric=True,
    )
    v2_load = LoadCase(
        name="Carga V2 (Mx=50 N·m/m)",
        N=(0.0, 0.0, 0.0),
        M=(50.0, 0.0, 0.0),
        load_type="Flexión pura",
        material_name="Material V",
    )

    v3_lam = Laminate(
        name="V3 [0/45/-45/90]s",
        plies=[
            Ply(0.0, 0.15, mat_a, FailureCriterion.TSAI_WU),
            Ply(45.0, 0.15, mat_a, FailureCriterion.TSAI_WU),
            Ply(-45.0, 0.15, mat_a, FailureCriterion.TSAI_WU),
            Ply(90.0, 0.15, mat_a, FailureCriterion.TSAI_WU),
        ],
        symmetric=True,
    )
    v3_load = LoadCase(
        name="Carga V3 (Nx=200 kN/m)",
        N=(200.0, 0.0, 0.0),
        M=(0.0, 0.0, 0.0),
        load_type="Tracción uniaxial",
        material_name="Material A",
    )

    return {
        "V1": ValidationCase(
            code="V1",
            name="Validación V1: [0/90]s — Tracción uniaxial",
            laminate=v1_lam,
            load_case=v1_load,
            reference_values={
                "eps0_x": 1.4826091026688452e-3,
                "eps0_y": -4.236026007625272e-5,
                "Ex_mpa": 84310.8273,
                "Exf_mpa": 141423.0705,
                "Eyf_mpa": 27081.0135,
            },
        ),
        "V2": ValidationCase(
            code="V2",
            name="Validación V2: [0/±45]s — Flexión pura",
            laminate=v2_lam,
            load_case=v2_load,
            reference_values={
                "kappa_x_m": 2.947582685512125,
                "kappa_y_m": -1.6582805652402481,
                "kappa_xy_m": -0.7143377637207565,
                "Ex_mpa": 64854.0,
                "Exf_mpa": 117798.9761,
                "Eyf_mpa": 14554.1780,
                "Gxyf_mpa": 11616.9180,
            },
        ),
        "V3": ValidationCase(
            code="V3",
            name="Validación V3: [0/±45/90]s — FPF y LPF",
            laminate=v3_lam,
            load_case=v3_load,
            reference_values={
                "eps0_x": 3.082546497516858e-3,
                "eps0_y": -9.595306245009848e-4,
                "Ex_mpa": 54067.8516,
                "Exf_mpa": 89742.5339,
                "Eyf_mpa": 21978.8549,
                "r_fpf": 1.59840823,
                "r_lpf": 3.018376,
            },
        ),
    }


def get_validation_case(code: str) -> ValidationCase:
    cases = get_validation_cases()
    norm = code.strip().upper()
    if norm not in cases:
        raise KeyError(f"Caso de validación desconocido: '{code}'. Use 'V1', 'V2' o 'V3'.")
    return cases[norm]


def get_caso2_laminate() -> Laminate:
    """Retorna el laminado de referencia Caso 2: [(±45)₂/0/90]s con Material B."""
    mat_b = _build_material_b()
    return Laminate(
        name="Caso 2 [(±45)₂/0/90]s",
        plies=[
            Ply(45.0, 0.25, mat_b, FailureCriterion.TSAI_WU),
            Ply(-45.0, 0.25, mat_b, FailureCriterion.TSAI_WU),
            Ply(45.0, 0.25, mat_b, FailureCriterion.TSAI_WU),
            Ply(-45.0, 0.25, mat_b, FailureCriterion.TSAI_WU),
            Ply(0.0, 0.25, mat_b, FailureCriterion.TSAI_WU),
            Ply(90.0, 0.25, mat_b, FailureCriterion.TSAI_WU),
        ],
        symmetric=True,
    )


def get_design_cases() -> dict[int, LoadCase]:
    """Retorna los 11 casos de diseño de la Tabla 4 (Sección 2.4 y Tabla 4)."""
    specs = [
        (1, "Tracción uniaxial", "Material A", (800.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 0.004, None, None, None),
        (2, "Tracción biaxial", "Material B", (250.0, 250.0, 0.0), (0.0, 0.0, 0.0), 1.0, 0.005, None, None, None),
        (3, "Corte puro", "Material A", (0.0, 0.0, 250.0), (0.0, 0.0, 0.0), 1.0, 0.006, None, None, None),
        (4, "Compresión + tracción", "Material A", (-500.0, 150.0, 0.0), (0.0, 0.0, 0.0), 1.0, 0.004, None, None, None),
        (5, "Tracción + corte", "Material B", (300.0, 0.0, 120.0), (0.0, 0.0, 0.0), 1.0, 0.006, None, None, None),
        (6, "Flexión pura", "Material A", (0.0, 0.0, 0.0), (150.0, 0.0, 0.0), 1.0, None, None, None, 60.0),
        (7, "Flexión biaxial", "Material B", (0.0, 0.0, 0.0), (80.0, 80.0, 0.0), 1.0, None, 1.5, None, None),
        (8, "Torsión", "Material A", (0.0, 0.0, 0.0), (0.0, 0.0, 60.0), 1.0, None, 2.0, None, None),
        (9, "Membrana + flexión", "Material A", (300.0, 0.0, 0.0), (80.0, 0.0, 0.0), 1.0, None, 1.0, None, None),
        (10, "Corte + torsión", "Material B", (0.0, 0.0, 100.0), (0.0, 0.0, 30.0), 1.0, 0.008, None, None, None),
        (11, "Combinado general", "Material A", (300.0, -150.0, 150.0), (60.0, 20.0, 0.0), 1.0, 0.004, None, None, None),
    ]
    result: dict[int, LoadCase] = {}
    for cid, ltype, mname, n_vec, m_vec, r_min, max_eps, max_k, min_ex, min_exf in specs:
        req = DesignRequirements(
            r_min=r_min,
            max_eps0=max_eps,
            max_kappa_m=max_k,
            min_ex_gpa=min_ex,
            min_exf_gpa=min_exf,
        )
        result[cid] = LoadCase(
            name=f"Caso {cid}: {ltype}",
            N=n_vec,
            M=m_vec,
            load_type=ltype,
            material_name=mname,
            requirements=req,
            group_id=cid,
            description=f"Caso {cid} de Tabla 4 ({ltype}, {mname})",
        )
    return result


def get_design_case(case_id: int) -> LoadCase:
    cases = get_design_cases()
    if case_id not in cases:
        raise KeyError(f"Caso de diseño desconocido: {case_id}. Use un entero entre 1 y 11.")
    return cases[case_id]
