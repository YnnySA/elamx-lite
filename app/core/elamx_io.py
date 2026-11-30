# Implements: specs/elamx_io.md
"""Lector y escritor de archivos XML compatibles con eLamX² (.elamx)."""

from __future__ import annotations

import re
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .models import FailureCriterion, Laminate, LoadCase, Material, Ply, safe_parse_float


_ELAMX_TO_CRITERION: dict[str, FailureCriterion] = {
    "de.elamx.laminate.addFailureCriteria.TsaiWu": FailureCriterion.TSAI_WU,
    "de.elamx.laminate.addFailureCriteria.MaxStress": FailureCriterion.MAX_STRESS,
    "de.elamx.laminate.addFailureCriteria.TsaiHill": FailureCriterion.TSAI_HILL,
}

_CRITERION_TO_ELAMX: dict[FailureCriterion, str] = {
    FailureCriterion.TSAI_WU: "de.elamx.laminate.addFailureCriteria.TsaiWu",
    FailureCriterion.MAX_STRESS: "de.elamx.laminate.addFailureCriteria.MaxStress",
    FailureCriterion.TSAI_HILL: "de.elamx.laminate.addFailureCriteria.TsaiHill",
}

_STRENGTH_TAGS: tuple[str, ...] = (
    "RParTen",
    "RParCom",
    "RNorTen",
    "RNorCom",
    "RShear",
)

_STRAIN_TAGS: tuple[str, ...] = (
    "epsilon_x",
    "epsilon_y",
    "gamma_xy",
    "kappa_x",
    "kappa_y",
    "kappa_xy",
)

_XXE_PATTERN = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", flags=re.IGNORECASE)


@dataclass
class ElamxProjectData:
    """Datos importados desde un archivo o cadena XML .elamx."""

    materials: list[Material]
    laminates: list[Laminate]
    load_cases: list[LoadCase]
    laminate_load_map: dict[str, list[LoadCase]] = field(default_factory=dict)
    stored_strains: dict[str, tuple[float, float, float, float, float, float]] = field(
        default_factory=dict
    )
    warnings: list[str] = field(default_factory=list)


def _parse_xml_bool(raw: str | None, default: bool = False, context: str = "") -> bool:
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm == "true":
        return True
    if norm == "false":
        return False
    raise ValueError(
        f"Valor booleano inválido en XML ({context}): '{raw}'. Se esperaba 'true' o 'false'."
    )


def _parse_elamx_criterion(text: str | None, warnings: list[str]) -> FailureCriterion:
    if text is None or not text.strip():
        return FailureCriterion.TSAI_WU
    raw = text.strip()
    if raw in _ELAMX_TO_CRITERION:
        return _ELAMX_TO_CRITERION[raw]
    suffix = raw.rsplit(".", 1)[-1]
    try:
        return FailureCriterion.from_str(suffix)
    except ValueError:
        warnings.append(
            f"Criterio de falla no soportado en eLamX² ('{raw}'); "
            "se usará 'Tsai-Wu' por defecto."
        )
        return FailureCriterion.TSAI_WU


def _get_required_float(parent: ET.Element, tag: str, context: str) -> float:
    el = parent.find(tag)
    if el is None or el.text is None or not el.text.strip():
        raise ValueError(f"Falta la etiqueta obligatoria '<{tag}>' en {context}.")
    return safe_parse_float(el.text)


def _get_optional_float(
    parent: ET.Element,
    tag: str,
    default: float = 0.0,
) -> float:
    el = parent.find(tag)
    if el is None or el.text is None or not el.text.strip():
        return default
    return safe_parse_float(el.text)


def _read_xml_source(source: str | bytes | bytearray | Path) -> str:
    if isinstance(source, (bytes, bytearray)):
        try:
            text = bytes(source).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("El contenido binario .elamx no es UTF-8 válido.") from exc
        if not text.strip():
            raise ValueError("El archivo o contenido .elamx está vacío.")
        return text

    if isinstance(source, Path):
        if not source.exists():
            raise FileNotFoundError(f"No se encontró el archivo .elamx: '{source}'.")
        if not source.is_file():
            raise ValueError(f"La ruta proporcionada no es un archivo válido: '{source}'.")
        text = source.read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError(f"El archivo .elamx está vacío: '{source}'.")
        return text

    if isinstance(source, str):
        stripped = source.lstrip()
        if not stripped:
            raise ValueError("La entrada .elamx está vacía.")
        if stripped.startswith("<"):
            return source
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo .elamx: '{source}'.")
        if not path.is_file():
            raise ValueError(f"La ruta proporcionada no es un archivo válido: '{source}'.")
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError(f"El archivo .elamx está vacío: '{source}'.")
        return text

    raise ValueError("La fuente .elamx debe ser una ruta (Path/str), texto XML o bytes.")


def load_elamx(source: str | bytes | bytearray | Path) -> ElamxProjectData:
    """Lee y valida un archivo o texto XML .elamx, retornando materiales, laminados y cargas."""
    xml_text = _read_xml_source(source)

    if _XXE_PATTERN.search(xml_text):
        raise ValueError(
            "Archivo .elamx rechazado por seguridad: no se permiten declaraciones DOCTYPE ni ENTITY."
        )

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"XML .elamx mal formado: {exc}") from exc

    if root.tag != "elamx":
        raise ValueError(
            f"Raíz XML inválida: se esperaba '<elamx>', se encontró '<{root.tag}>'."
        )

    warnings: list[str] = []

    # Paso 1: Parsear todos los materiales primero, sin importar el orden en el XML.
    materials_by_uuid: dict[str, Material] = {}
    materials_order: list[Material] = []
    thickness_assigned_uuids: set[str] = set()

    for m_idx, mat_el in enumerate(root.findall(".//materials/material"), start=1):
        mat_uuid = (mat_el.get("uuid") or "").strip()
        if not mat_uuid:
            raise ValueError(f"El material #{m_idx} en el archivo .elamx no tiene atributo 'uuid'.")
        if mat_uuid in materials_by_uuid:
            raise ValueError(f"UUID de material duplicado en el archivo .elamx: '{mat_uuid}'.")

        mat_name = (mat_el.get("name") or "").strip() or f"Material {m_idx}"
        ctx = f"el material '{mat_name}'"

        E1 = _get_required_float(mat_el, "Epar", ctx)
        E2 = _get_required_float(mat_el, "Enor", ctx)
        nu12 = _get_required_float(mat_el, "nue12", ctx)
        G12 = _get_required_float(mat_el, "G", ctx)
        f12_star = _get_optional_float(
            mat_el,
            "de.elamx.laminate.addFailureCriteria.TsaiWu.f12star",
            default=-0.5,
        )

        parsed_strengths: dict[str, float | None] = {}
        for tag in _STRENGTH_TAGS:
            el = mat_el.find(tag)
            if el is None or el.text is None or not el.text.strip():
                parsed_strengths[tag] = None
            else:
                val = safe_parse_float(el.text)
                if val < 0.0:
                    raise ValueError(
                        f"La resistencia '<{tag}>' en {ctx} no puede ser negativa ({val})."
                    )
                parsed_strengths[tag] = None if val == 0.0 else val

        positive_count = sum(1 for v in parsed_strengths.values() if v is not None)
        if 0 < positive_count < len(_STRENGTH_TAGS):
            raise ValueError(
                f"El material '{mat_name}' en el archivo .elamx tiene resistencias incompletas: "
                "deben definirse las 5 resistencias positivas o todas nulas/ausentes."
            )

        mat = Material(
            name=mat_name,
            E1=E1,
            E2=E2,
            nu12=nu12,
            G12=G12,
            Xt=parsed_strengths["RParTen"],
            Xc=parsed_strengths["RParCom"],
            Yt=parsed_strengths["RNorTen"],
            Yc=parsed_strengths["RNorCom"],
            S=parsed_strengths["RShear"],
            f12_star=f12_star,
            default_thickness=0.15,
            description="Importado desde archivo .elamx",
        )
        materials_by_uuid[mat_uuid] = mat
        materials_order.append(mat)

    # Paso 2: Parsear laminados, láminas y cálculos (<calculation>).
    laminates: list[Laminate] = []
    load_cases: list[LoadCase] = []
    laminate_load_map: dict[str, list[LoadCase]] = {}
    stored_strains: dict[str, tuple[float, float, float, float, float, float]] = {}
    used_lam_names: set[str] = set()
    used_lc_names: set[str] = set()

    for l_idx, lam_el in enumerate(root.findall(".//laminates/laminate"), start=1):
        base_lam_name = (lam_el.get("name") or "").strip() or f"Laminado {l_idx}"
        lam_name = base_lam_name
        if lam_name in used_lam_names:
            suffix_idx = 2
            while f"{base_lam_name} ({suffix_idx})" in used_lam_names:
                suffix_idx += 1
            lam_name = f"{base_lam_name} ({suffix_idx})"
        used_lam_names.add(lam_name)

        symmetric = _parse_xml_bool(lam_el.get("symmetric"), False, f"{lam_name}.symmetric")
        with_middle_layer = _parse_xml_bool(
            lam_el.get("with_middle_layer"), False, f"{lam_name}.with_middle_layer"
        )
        invert_z = _parse_xml_bool(lam_el.get("invert_z"), False, f"{lam_name}.invert_z")
        offset_raw = lam_el.get("offset")
        offset = safe_parse_float(offset_raw) if offset_raw is not None and offset_raw.strip() else 0.0

        plies: list[Ply] = []
        for p_idx, layer_el in enumerate(lam_el.findall("layer"), start=1):
            layer_ctx = f"la lámina {p_idx} de '{lam_name}'"
            thickness = _get_required_float(layer_el, "thickness", layer_ctx)
            angle = _get_required_float(layer_el, "angle", layer_ctx)

            mat_ref_el = layer_el.find("material")
            if mat_ref_el is None or mat_ref_el.text is None or not mat_ref_el.text.strip():
                raise ValueError(f"Falta la referencia '<material>' en {layer_ctx}.")
            mat_uuid = mat_ref_el.text.strip()
            if mat_uuid not in materials_by_uuid:
                raise ValueError(
                    f"El material UUID '{mat_uuid}' referenciado en {layer_ctx} no existe en '<materials>'."
                )
            mat = materials_by_uuid[mat_uuid]

            if mat_uuid not in thickness_assigned_uuids and thickness > 0.0:
                mat.default_thickness = thickness
                thickness_assigned_uuids.add(mat_uuid)

            crit_el = layer_el.find("criterion")
            criterion = _parse_elamx_criterion(
                crit_el.text if crit_el is not None else None,
                warnings,
            )
            layer_name = (layer_el.get("name") or "").strip()
            plies.append(
                Ply(
                    angle=angle,
                    thickness=thickness,
                    material=mat,
                    criterion=criterion,
                    name=layer_name,
                )
            )

        if not plies:
            raise ValueError(f"El laminado '{lam_name}' no contiene ninguna lámina '<layer>'.")

        laminate = Laminate(
            name=lam_name,
            plies=plies,
            symmetric=symmetric,
            with_middle_layer=with_middle_layer,
            offset=offset,
            invert_z=invert_z,
        )
        laminates.append(laminate)
        laminate_load_map[lam_name] = []

        for c_idx, calc_el in enumerate(lam_el.findall("calculation"), start=1):
            raw_calc_name = (calc_el.get("name") or "").strip()
            if not raw_calc_name or raw_calc_name.lower() == "calculation":
                candidate_lc_name = (
                    f"{lam_name} — Cálculo {c_idx}"
                    if len(lam_el.findall("calculation")) > 1
                    else f"{lam_name} — Carga"
                )
            elif raw_calc_name in used_lc_names:
                candidate_lc_name = f"{lam_name} — {raw_calc_name}"
            else:
                candidate_lc_name = raw_calc_name

            lc_name = candidate_lc_name
            dup_idx = 2
            while lc_name in used_lc_names:
                lc_name = f"{candidate_lc_name} ({dup_idx})"
                dup_idx += 1
            used_lc_names.add(lc_name)

            nx = _get_optional_float(calc_el, "n_x", 0.0)
            ny = _get_optional_float(calc_el, "n_y", 0.0)
            nxy = _get_optional_float(calc_el, "n_xy", 0.0)
            mx = _get_optional_float(calc_el, "m_x", 0.0)
            my = _get_optional_float(calc_el, "m_y", 0.0)
            mxy = _get_optional_float(calc_el, "m_xy", 0.0)

            deltat = _get_optional_float(calc_el, "deltat", 0.0)
            deltah = _get_optional_float(calc_el, "deltah", 0.0)
            if abs(deltat) > 0.0 or abs(deltah) > 0.0:
                warnings.append(
                    f"El cálculo '{lc_name}' incluye efectos higrotérmicos "
                    f"(ΔT={deltat:g}, ΔH={deltah:g}), omitidos en el análisis CLT mecánico."
                )

            mask = tuple(
                _parse_xml_bool(
                    calc_el.findtext(f"useStrain{i}"),
                    False,
                    f"{lc_name}.useStrain{i}",
                )
                for i in range(6)
            )
            stored_vec = tuple(
                _get_optional_float(calc_el, tag, 0.0) for tag in _STRAIN_TAGS
            )
            assert len(stored_vec) == 6
            stored_strains[lc_name] = stored_vec  # type: ignore[assignment]

            prescribed_vals = tuple(
                stored_vec[i] if mask[i] else 0.0 for i in range(6)
            )

            load_case = LoadCase(
                name=lc_name,
                N=(nx, ny, nxy),
                M=(mx, my, mxy),
                material_name=plies[0].material.name,
                prescribed_strain_mask=mask,
                prescribed_strain_vals=prescribed_vals,
                description=f"Importado de '{lam_name}' (.elamx)",
            )
            load_cases.append(load_case)
            laminate_load_map[lam_name].append(load_case)

    return ElamxProjectData(
        materials=materials_order,
        laminates=laminates,
        load_cases=load_cases,
        laminate_load_map=laminate_load_map,
        stored_strains=stored_strains,
        warnings=warnings,
    )


def _match_load_cases_to_laminates(
    laminates: Sequence[Laminate],
    load_cases: Sequence[LoadCase] | None,
) -> dict[int, list[LoadCase]]:
    mapped: dict[int, list[LoadCase]] = {i: [] for i in range(len(laminates))}
    if not load_cases or not laminates:
        return mapped

    if len(laminates) == 1:
        mapped[0].extend(load_cases)
        return mapped

    unmatched: list[tuple[int, LoadCase]] = []
    for idx, lc in enumerate(load_cases):
        exact_matches = [
            i for i, lam in enumerate(laminates) if lam.name == lc.name or lc.name.startswith(f"{lam.name} — ")
        ]
        if len(exact_matches) == 1:
            mapped[exact_matches[0]].append(lc)
        else:
            unmatched.append((idx, lc))

    if unmatched:
        if len(unmatched) == len(load_cases) and len(load_cases) == len(laminates):
            for i, lc in enumerate(load_cases):
                mapped[i].append(lc)
        else:
            for _, lc in unmatched:
                mat_matches = [
                    i
                    for i, lam in enumerate(laminates)
                    if lc.material_name and any(p.material.name == lc.material_name for p in lam.plies)
                ]
                target_idx = mat_matches[0] if mat_matches else 0
                mapped[target_idx].append(lc)

    return mapped


def export_elamx(
    materials: Sequence[Material],
    laminates: Sequence[Laminate],
    load_cases: Sequence[LoadCase] | None = None,
) -> str:
    """Exporta materiales, laminados y casos de carga al formato XML .elamx (v1)."""
    for mat in materials:
        if not isinstance(mat, Material):
            raise ValueError("Todos los elementos de 'materials' deben ser instancias de Material.")
    for lam in laminates:
        if not isinstance(lam, Laminate):
            raise ValueError("Todos los elementos de 'laminates' deben ser instancias de Laminate.")
    if load_cases is not None:
        for lc in load_cases:
            if not isinstance(lc, LoadCase):
                raise ValueError("Todos los elementos de 'load_cases' deben ser instancias de LoadCase.")

    # Registrar materiales explícitos y los referenciados por las láminas,
    # deduplicando por propiedades materiales equivalentes.
    ordered_mats: list[Material] = []
    mat_uuid_by_id: dict[int, str] = {}
    mat_uuid_by_key: dict[tuple[object, ...], str] = {}

    def _material_key(mat: Material) -> tuple[object, ...]:
        return (
            mat.name,
            float(mat.E1),
            float(mat.E2),
            float(mat.nu12),
            float(mat.G12),
            None if mat.Xt is None else float(mat.Xt),
            None if mat.Xc is None else float(mat.Xc),
            None if mat.Yt is None else float(mat.Yt),
            None if mat.Yc is None else float(mat.Yc),
            None if mat.S is None else float(mat.S),
            float(mat.f12_star),
        )

    def _register_material(mat: Material) -> str:
        obj_id = id(mat)
        if obj_id in mat_uuid_by_id:
            return mat_uuid_by_id[obj_id]
        mkey = _material_key(mat)
        if mkey in mat_uuid_by_key:
            existing_uuid = mat_uuid_by_key[mkey]
            mat_uuid_by_id[obj_id] = existing_uuid
            return existing_uuid
        new_uuid = str(uuid.uuid4())
        mat_uuid_by_key[mkey] = new_uuid
        mat_uuid_by_id[obj_id] = new_uuid
        ordered_mats.append(mat)
        return new_uuid

    for mat in materials:
        _register_material(mat)
    for lam in laminates:
        for ply in lam.plies:
            _register_material(ply.material)

    root = ET.Element("elamx", version="1")
    materials_el = ET.SubElement(root, "materials")

    for mat in ordered_mats:
        mat_uuid = mat_uuid_by_id[id(mat)]
        mat_el = ET.SubElement(
            materials_el,
            "material",
            attrib={
                "class": "de.elamx.laminate.DefaultMaterial",
                "name": mat.name,
                "uuid": mat_uuid,
            },
        )
        ET.SubElement(mat_el, "Epar").text = repr(float(mat.E1))
        ET.SubElement(mat_el, "Enor").text = repr(float(mat.E2))
        ET.SubElement(mat_el, "nue12").text = repr(float(mat.nu12))
        ET.SubElement(mat_el, "G").text = repr(float(mat.G12))
        for zero_tag in ("G13", "G23", "rho", "alphaTPar", "alphaTNor", "betaPar", "betaNor"):
            ET.SubElement(mat_el, zero_tag).text = "0.0"

        if mat.has_strengths:
            assert (
                mat.Xt is not None
                and mat.Xc is not None
                and mat.Yt is not None
                and mat.Yc is not None
                and mat.S is not None
            )
            ET.SubElement(mat_el, "RParTen").text = repr(float(mat.Xt))
            ET.SubElement(mat_el, "RParCom").text = repr(float(mat.Xc))
            ET.SubElement(mat_el, "RNorTen").text = repr(float(mat.Yt))
            ET.SubElement(mat_el, "RNorCom").text = repr(float(mat.Yc))
            ET.SubElement(mat_el, "RShear").text = repr(float(mat.S))

        ET.SubElement(
            mat_el,
            "de.elamx.laminate.addFailureCriteria.TsaiWu.f12star",
        ).text = repr(float(mat.f12_star))

    laminates_el = ET.SubElement(root, "laminates")
    lam_loads = _match_load_cases_to_laminates(laminates, load_cases)

    for l_idx, lam in enumerate(laminates):
        lam_el = ET.SubElement(
            laminates_el,
            "laminate",
            attrib={
                "invert_z": "true" if lam.invert_z else "false",
                "name": lam.name,
                "offset": repr(float(lam.offset)),
                "symmetric": "true" if lam.symmetric else "false",
                "uuid": str(uuid.uuid4()),
                "with_middle_layer": "true" if lam.with_middle_layer else "false",
            },
        )
        for p_idx, ply in enumerate(lam.plies, start=1):
            ply_uuid = mat_uuid_by_id[id(ply.material)]
            layer_name = ply.name.strip() if ply.name.strip() else f"Lámina {p_idx}"
            layer_el = ET.SubElement(
                lam_el,
                "layer",
                attrib={
                    "name": layer_name,
                    "uuid": str(uuid.uuid4()),
                },
            )
            ET.SubElement(layer_el, "thickness").text = repr(float(ply.thickness))
            ET.SubElement(layer_el, "angle").text = repr(float(ply.angle))
            ET.SubElement(layer_el, "material").text = ply_uuid
            ET.SubElement(layer_el, "criterion").text = _CRITERION_TO_ELAMX[ply.criterion]

        for lc in lam_loads[l_idx]:
            calc_el = ET.SubElement(lam_el, "calculation", attrib={"name": lc.name})
            ET.SubElement(calc_el, "n_x").text = repr(float(lc.N[0]))
            ET.SubElement(calc_el, "n_y").text = repr(float(lc.N[1]))
            ET.SubElement(calc_el, "n_xy").text = repr(float(lc.N[2]))
            ET.SubElement(calc_el, "m_x").text = repr(float(lc.M[0]))
            ET.SubElement(calc_el, "m_y").text = repr(float(lc.M[1]))
            ET.SubElement(calc_el, "m_xy").text = repr(float(lc.M[2]))
            ET.SubElement(calc_el, "deltat").text = "0.0"
            ET.SubElement(calc_el, "deltah").text = "0.0"
            for i in range(6):
                ET.SubElement(calc_el, f"useStrain{i}").text = (
                    "true" if lc.prescribed_strain_mask[i] else "false"
                )
            for i, tag in enumerate(_STRAIN_TAGS):
                val = lc.prescribed_strain_vals[i] if lc.prescribed_strain_mask[i] else 0.0
                ET.SubElement(calc_el, tag).text = repr(float(val))

    ET.indent(root, space="    ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
