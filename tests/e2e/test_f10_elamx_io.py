"""Feature F10 E2E Tests: .elamx XML Import, Export & Unit Conversions."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from tests.e2e._ui_helpers import get_kappa_m
from tests.e2e.conftest import (
    CASO2_ELAMX,
    CASO_2_ELAMX,
    V1_ELAMX,
    V2_ELAMX,
    V3_ELAMX,
    assert_rel_pct,
)


# =============================================================================
# Tier 1 — Contract & Core Functional Surface (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.f10
def test_t1_f10_01_elamx_xml_section_order_independence(core_elamx_io):
    # Caso_2.elamx has <laminates> before <materials>; V3.elamx has <materials> before <laminates>
    d_c2 = core_elamx_io.load_elamx(CASO_2_ELAMX)
    d_v3 = core_elamx_io.load_elamx(V3_ELAMX)
    assert len(d_c2.materials) == 2 and len(d_c2.laminates) == 3
    assert len(d_v3.materials) == 1 and len(d_v3.laminates) == 1


@pytest.mark.tier1
@pytest.mark.f10
def test_t1_f10_02_elamx_unit_conversion_and_curvature_scale(
    core_models, core_elamx_io, make_material, make_laminate
):
    d_v2 = core_elamx_io.load_elamx(V2_ELAMX)
    assert math.isclose(d_v2.materials[0].E1, 160_000.0, rel_tol=1e-12)
    assert math.isclose(float(d_v2.load_cases[0].M[0]), 50.0, rel_tol=1e-12)

    # Prescribed curvature: internal 1/mm (0.0025 1/mm = 2.5 m^-1)
    mat = make_material("A")
    lam = make_laminate("Curv", "[0/90]s", mat)
    lc = core_models.LoadCase(
        name="CurvTest",
        N=np.zeros(3),
        M=np.zeros(3),
        prescribed_strain_mask=[False, False, False, True, False, False],
        prescribed_strain_vals=np.array([0.0, 0.0, 0.0, 0.0025, 0.0, 0.0]),
    )
    xml_str = core_elamx_io.export_elamx([mat], [lam], [lc])
    root = ET.fromstring(xml_str)
    kx_node = root.find(".//calculation/kappa_x")
    assert kx_node is not None
    assert math.isclose(float(kx_node.text), 0.0025, rel_tol=1e-9)

    reimported = core_elamx_io.load_elamx(xml_str.encode("utf-8"))
    assert math.isclose(float(reimported.load_cases[0].prescribed_strain_vals[3]), 0.0025, rel_tol=1e-9)


@pytest.mark.tier1
@pytest.mark.f10
@pytest.mark.parametrize(
    "bad_xml",
    [
        b"not xml at all",
        b"<elamx><materials>",
        (
            b'<?xml version="1.0" encoding="UTF-8"?><elamx version="1"><materials/>'
            b'<laminates><laminate name="X" symmetric="false" with_middle_layer="false" invert_z="false" offset="0.0">'
            b'<layer name="L1"><thickness>0.15</thickness><angle>0</angle><material>missing-uuid</material>'
            b'<criterion>de.elamx.laminate.addFailureCriteria.TsaiWu</criterion></layer>'
            b"</laminate></laminates></elamx>"
        ),
        (
            b'<?xml version="1.0" encoding="UTF-8"?><elamx version="1"><materials>'
            b'<material name="M" uuid="u1"><Epar>140000</Epar><Enor>10000</Enor><nue12>0.3</nue12><G>5000</G></material>'
            b'</materials><laminates><laminate name="X" symmetric="false" with_middle_layer="false" invert_z="false" offset="0.0">'
            b'<layer name="L1"><thickness>-0.1</thickness><angle>0</angle><material>u1</material>'
            b'<criterion>de.elamx.laminate.addFailureCriteria.TsaiWu</criterion></layer>'
            b"</laminate></laminates></elamx>"
        ),
    ],
)
def test_t1_f10_03_elamx_malformed_xml_rejection(core_elamx_io, bad_xml):
    with pytest.raises(ValueError):
        core_elamx_io.load_elamx(bad_xml)


@pytest.mark.tier1
@pytest.mark.f10
def test_t1_f10_04_elamx_export_xml_schema_and_tags(
    core_models, core_elamx_io, make_material, make_laminate
):
    mat = make_material("A")
    lam = make_laminate("ExportTest", "[0/±45/90]s", mat)
    lc = core_models.LoadCase(
        name="CargaV3", N=np.array([200.0, 0.0, 0.0]), M=np.zeros(3)
    )
    xml_str = core_elamx_io.export_elamx([mat], [lam], [lc])
    root = ET.fromstring(xml_str)

    assert root.tag == "elamx"
    mat_node = root.find("./materials/material")
    assert mat_node is not None
    assert mat_node.attrib.get("class") == "de.elamx.laminate.DefaultMaterial"
    for tag, expected in (
        ("Epar", 140000.0),
        ("Enor", 10000.0),
        ("nue12", 0.3),
        ("G", 5000.0),
        ("RParTen", 1500.0),
        ("RParCom", 1200.0),
        ("RNorTen", 50.0),
        ("RNorCom", 200.0),
        ("RShear", 70.0),
        ("de.elamx.laminate.addFailureCriteria.TsaiWu.f12star", -0.5),
    ):
        node = mat_node.find(tag)
        assert node is not None, f"Missing <{tag}> in exported XML"
        assert math.isclose(float(node.text), expected, rel_tol=1e-9)

    lam_node = root.find("./laminates/laminate")
    assert lam_node is not None
    for attr in ("symmetric", "with_middle_layer", "invert_z", "offset"):
        assert attr in lam_node.attrib

    layers = lam_node.findall("./layer")
    assert len(layers) >= 4
    mat_uuid = mat_node.attrib.get("uuid")
    for lyr in layers:
        assert lyr.find("thickness") is not None
        assert lyr.find("angle") is not None
        assert lyr.find("material").text == mat_uuid
        assert lyr.find("criterion") is not None

    calc_node = lam_node.find("./calculation")
    assert calc_node is not None
    assert math.isclose(float(calc_node.find("n_x").text), 200.0, rel_tol=1e-9)


@pytest.mark.tier1
@pytest.mark.f10
def test_t1_f10_05_elamx_criterion_mapping_all_three(
    core_models, core_elamx_io, make_material
):
    mat = make_material("A")
    plies = [
        core_models.Ply(0.0, 0.15, mat, criterion=core_models.FailureCriterion.TSAI_WU),
        core_models.Ply(45.0, 0.15, mat, criterion=core_models.FailureCriterion.MAX_STRESS),
        core_models.Ply(90.0, 0.15, mat, criterion=core_models.FailureCriterion.TSAI_HILL),
    ]
    lam = core_models.Laminate("CritMap", plies=plies, symmetric=False)
    xml_str = core_elamx_io.export_elamx([mat], [lam], [])
    root = ET.fromstring(xml_str)
    crit_texts = [el.text for el in root.findall(".//layer/criterion")]
    assert "TsaiWu" in crit_texts[0]
    assert "MaxStress" in crit_texts[1]
    assert "TsaiHill" in crit_texts[2]

    reloaded = core_elamx_io.load_elamx(xml_str.encode("utf-8"))
    reloaded_crits = [p.criterion for p in reloaded.laminates[0].plies]
    assert reloaded_crits == [
        core_models.FailureCriterion.TSAI_WU,
        core_models.FailureCriterion.MAX_STRESS,
        core_models.FailureCriterion.TSAI_HILL,
    ]


# =============================================================================
# Tier 2 — Behavioral & Compatibility Tests (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.f10
def test_t2_f10_01_load_caso_2_elamx_multilaminate_degraded_mat(core_elamx_io):
    data = core_elamx_io.load_elamx(CASO_2_ELAMX)
    assert len(data.materials) == 2
    assert len(data.laminates) == 3

    mat_deg = [m for m in data.materials if "degradado" in m.name.lower()][0]
    assert math.isclose(mat_deg.E2, 10.0, rel_tol=1e-9)
    assert math.isclose(mat_deg.G12, 4.0, rel_tol=1e-9)
    assert math.isclose(mat_deg.nu12, 0.0, abs_tol=1e-12)

    names = [lam.name for lam in data.laminates]
    assert all(n == n.strip() for n in names)
    assert [len(lam.expanded_plies()) for lam in data.laminates] == [8, 12, 12]


@pytest.mark.tier2
@pytest.mark.f10
def test_t2_f10_02_new_laminate_03_degraded_clt_match(core_elamx_io, core_clt):
    data = core_elamx_io.load_elamx(CASO_2_ELAMX)
    idx = next(i for i, l in enumerate(data.laminates) if "03" in l.name)
    lam3 = data.laminates[idx]
    lc3 = data.load_cases[idx]
    res = core_clt.solve_clt(lam3, lc3.N, lc3.M)
    assert math.isclose(float(res.eps0[0]), 0.004165625260351579, rel_tol=1e-7)
    assert math.isclose(float(res.eps0[1]), 0.00416562526035158, rel_tol=1e-7)


@pytest.mark.tier2
@pytest.mark.f10
def test_t2_f10_03_load_validacion_elamx_files_and_solve(
    core_elamx_io, core_clt, core_failure, elamx_comparacion_data
):
    files = {
        "V1": V1_ELAMX,
        "V2": V2_ELAMX,
        "V3": V3_ELAMX,
        "Caso2": CASO2_ELAMX,
    }
    for key, fpath in files.items():
        data = core_elamx_io.load_elamx(fpath)
        lam = data.laminates[0]
        lc = data.load_cases[0]
        clt_res = core_clt.solve_clt(lam, lc.N, lc.M)
        km = get_kappa_m(clt_res)
        actual_map = {
            "εx⁰": float(clt_res.eps0[0]),
            "εy⁰": float(clt_res.eps0[1]),
            "γxy⁰": float(clt_res.eps0[2]),
            "κx [1/m]": float(km[0]),
            "κy [1/m]": float(km[1]),
            "κxy [1/m]": float(km[2]),
        }
        if key in ("V3", "Caso2"):
            actual_map["R (Tsai-Wu)"] = float(
                core_failure.evaluate_laminate_failure(clt_res, lam).r_fpf
            )

        for row in elamx_comparacion_data[key]["filas"]:
            mag = row["magnitud"]
            if row["dif_pct"] is None:
                assert abs(actual_map[mag]) < 1e-10
            else:
                assert_rel_pct(actual_map[mag], float(row["elamx"]), 0.01, f"{key}.elamx {mag}")


@pytest.mark.tier2
@pytest.mark.f10
def test_t2_f10_04_round_trip_export_reimport_mixed_criteria_and_bc(
    core_models, core_elamx_io, core_clt, core_failure, make_material
):
    mat_a = make_material("A")
    mat_b = make_material("B")
    plies = [
        core_models.Ply(0.0, 0.15, mat_a, criterion=core_models.FailureCriterion.TSAI_WU),
        core_models.Ply(45.0, 0.25, mat_b, criterion=core_models.FailureCriterion.MAX_STRESS),
        core_models.Ply(90.0, 0.15, mat_a, criterion=core_models.FailureCriterion.TSAI_HILL),
    ]
    lam = core_models.Laminate("MixedRT", plies=plies, symmetric=False)
    lc = core_models.LoadCase(
        name="MixedBC",
        N=np.array([0.0, 20.0, 5.0]),
        M=np.array([10.0, 0.0, 0.0]),
        prescribed_strain_mask=[True, False, False, False, False, False],
        prescribed_strain_vals=np.array([0.001, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )

    clt_orig = core_clt.solve_clt(
        lam, lc.N, lc.M, lc.prescribed_strain_mask, lc.prescribed_strain_vals
    )
    rf_orig = core_failure.evaluate_laminate_failure(clt_orig, lam).r_fpf

    xml_str = core_elamx_io.export_elamx([mat_a, mat_b], [lam], [lc])
    rt = core_elamx_io.load_elamx(xml_str.encode("utf-8"))
    lam_rt = rt.laminates[0]
    lc_rt = rt.load_cases[0]
    clt_rt = core_clt.solve_clt(
        lam_rt, lc_rt.N, lc_rt.M, lc_rt.prescribed_strain_mask, lc_rt.prescribed_strain_vals
    )
    rf_rt = core_failure.evaluate_laminate_failure(clt_rt, lam_rt).r_fpf

    assert np.allclose(clt_orig.eps0, clt_rt.eps0, rtol=1e-9, atol=1e-12)
    assert np.allclose(clt_orig.kappa, clt_rt.kappa, rtol=1e-9, atol=1e-12)
    assert math.isclose(rf_orig, rf_rt, rel_tol=1e-9)


@pytest.mark.tier2
@pytest.mark.f10
def test_t2_f10_05_round_trip_symmetric_and_invert_z(
    core_elamx_io, core_clt, make_material, make_laminate
):
    mat = make_material("A")
    lam_sym = make_laminate("SymRT", "[0/±45/90]s", mat)
    lam_inv = make_laminate("InvRT", "0/45/90", mat, symmetric=False, invert_z=True)

    xml_str = core_elamx_io.export_elamx([mat], [lam_sym, lam_inv], [])
    rt = core_elamx_io.load_elamx(xml_str.encode("utf-8"))

    for orig, reloaded in zip((lam_sym, lam_inv), rt.laminates):
        assert [p.angle for p in orig.expanded_plies()] == [p.angle for p in reloaded.expanded_plies()]
        abd_o = core_clt.assemble_ABD(orig)
        abd_r = core_clt.assemble_ABD(reloaded)
        assert np.allclose(abd_o.ABD, abd_r.ABD, rtol=1e-9, atol=1e-9)
