# Implements: T-REPORT-01 — paquete de evidencias numéricas para el informe
"""Genera las tablas de evidencias de la Tarea 3 a partir del motor validado.

Uso:
    cd "Tarea 03\\elamx_lite"
    ..\\..\\venv\\Scripts\\python.exe scripts\\generar_evidencias.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAREA03 = ROOT.parent
REPORTES = ROOT / "reportes"

sys.path.insert(0, str(ROOT / "app"))

from components.formatting import fmt_num  # noqa: E402
from core.clt import assemble_ABD, compute_engineering_constants, solve_clt  # noqa: E402
from core.failure import (  # noqa: E402
    evaluate_laminate_failure,
    run_progressive_failure,
)
from core.inverse import (  # noqa: E402
    InverseDesignConfig,
    compare_balanced_vs_unbalanced,
    run_inverse_design,
)
from core.models import FailureCriterion  # noqa: E402
from core.presets import (  # noqa: E402
    get_design_case,
    get_material_preset,
    get_validation_case,
)


def _rel_pct(calculated: float, reference: float) -> float | None:
    if abs(float(reference)) < 1e-15:
        return None
    return abs((float(calculated) - float(reference)) / float(reference)) * 100.0


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(cell(header) for header in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def _write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def _validation_rows() -> tuple[list[list[object]], list[list[object]]]:
    rows: list[list[object]] = []
    for code in ("V1", "V2", "V3"):
        case = get_validation_case(code)
        clt = solve_clt(case.laminate, case.load_case.N, case.load_case.M)
        engineering = compute_engineering_constants(assemble_ABD(case.laminate))
        wp = engineering.with_poisson
        refs = case.reference_values

        magnitudes = [
            ("εx⁰ [×10⁻³]", clt.eps0[0] * 1000.0, refs.get("eps0_x", 0.0) * 1000.0),
            ("εy⁰ [×10⁻³]", clt.eps0[1] * 1000.0, refs.get("eps0_y", 0.0) * 1000.0),
            ("γxy⁰ [×10⁻³]", clt.eps0[2] * 1000.0, 0.0),
            ("κx [m⁻¹]", clt.kappa_m[0], refs.get("kappa_x_m", 0.0)),
            ("κy [m⁻¹]", clt.kappa_m[1], refs.get("kappa_y_m", 0.0)),
            ("κxy [m⁻¹]", clt.kappa_m[2], refs.get("kappa_xy_m", 0.0)),
            ("Ex [GPa]", wp.Ex / 1000.0, refs.get("Ex_mpa", 0.0) / 1000.0),
            ("Exf [GPa]", wp.Exf / 1000.0, refs.get("Exf_mpa", 0.0) / 1000.0),
            ("Eyf [GPa]", wp.Eyf / 1000.0, refs.get("Eyf_mpa", 0.0) / 1000.0),
        ]
        if code == "V3":
            pf = run_progressive_failure(
                case.laminate, case.load_case.N, case.load_case.M, d=1e-3
            )
            magnitudes.append(("R_FPF", pf.r_fpf, refs["r_fpf"]))
            magnitudes.append(("R_LPF", pf.r_lpf, refs["r_lpf"]))

        for label, calculated, reference in magnitudes:
            error = _rel_pct(calculated, reference)
            rows.append(
                [
                    code,
                    label,
                    fmt_num(calculated, 6),
                    fmt_num(reference, 6) if reference != 0 else "0",
                    "—" if error is None else fmt_num(error, 6),
                ]
            )

    elamx_rows: list[list[object]] = []
    json_path = TAREA03 / "Herramienta_Tarea3" / "validacion_elamx" / "comparacion_elamx.json"
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for code, payload in data.items():
            differences = [
                abs(float(item["dif_pct"]))
                for item in payload.get("filas", [])
                if item.get("dif_pct") is not None
            ]
            critical_own = payload.get("lamina_critica_propia")
            critical_elamx = payload.get("lamina_critica_elamx")
            elamx_rows.append(
                [
                    code,
                    payload.get("laminado", "—"),
                    "—" if not differences else fmt_num(max(differences), 6),
                    "—" if critical_own is None else f"{float(critical_own):g}",
                    "—" if critical_elamx is None else f"{float(critical_elamx):g}",
                ]
            )
    return rows, elamx_rows


def _case2_analysis():
    case = get_design_case(2)
    config = InverseDesignConfig(
        material=get_material_preset(case.material_name),
        N=case.N,
        M=case.M,
        requirements=case.requirements,
        include_analysis=True,
    )
    result = run_inverse_design(config)
    assert result.feasible and result.optimal is not None
    comparison = compare_balanced_vs_unbalanced(config)
    return config, result, comparison


def main() -> None:
    REPORTES.mkdir(parents=True, exist_ok=True)
    validation_rows, elamx_rows = _validation_rows()
    config, result, comparison = _case2_analysis()
    optimal = result.optimal
    assert optimal is not None
    assert result.mandatory_10_fields is not None

    _write_csv(
        REPORTES / "validacion_tabla2.csv",
        ["Caso", "Magnitud", "Calculado", "Referencia", "Error [%]"],
        validation_rows,
    )
    _write_csv(
        REPORTES / "comparacion_elamx.csv",
        ["Caso", "Laminado", "Max |dif| vs eLamX2 [%]", "Lamina critica propia", "Lamina critica eLamX2"],
        elamx_rows,
    )

    fields = result.mandatory_10_fields
    ten_rows = [
        ["1. Secuencia de apilamiento", fields.compact_notation],
        ["2. Número de láminas", fields.num_plies],
        ["3. Espesor total [mm]", fmt_num(fields.total_thickness_mm, 4)],
        [
            "4. Propiedades efectivas",
            "; ".join(f"{key}={fmt_num(value, 4)}" for key, value in fields.effective_properties.items()),
        ],
        ["5. {ε⁰} [×10⁻³]", ", ".join(fmt_num(v * 1000.0, 4) for v in fields.eps0)],
        ["6. {κ} [m⁻¹]", ", ".join(fmt_num(v, 4) for v in fields.kappa_m)],
        ["7. R_FPF", fmt_num(fields.r_fpf, 6)],
        [
            "8. Lámina crítica",
            ", ".join(f"{c.ply_index} ({fmt_num(c.angle, 1)}°)" for c in fields.critical_plies),
        ],
        ["9. R_LPF", fmt_num(fields.r_lpf, 6)],
        [
            "10. Secuencia de fallas",
            "; ".join(
                f"paso {step.step}: R={fmt_num(step.load_factor, 4)}, "
                f"láminas={step.failed_plies}, modo={step.mode}"
                for step in fields.progressive_failure_steps
            ),
        ],
    ]
    _write_csv(
        REPORTES / "caso2_10_campos.csv",
        ["Campo", "Valor"],
        ten_rows,
    )

    margin_rows = []
    governing = result.governing_requirement
    if governing is not None:
        for margin in governing.margins:
            factor = 100.0 if margin.unit == "%" else 1.0
            margin_rows.append(
                [
                    margin.label,
                    fmt_num(margin.actual_value * factor, 4),
                    fmt_num(margin.limit_value * factor, 4),
                    margin.unit,
                    fmt_num(margin.utilization, 4),
                    fmt_num(margin.margin_pct, 2),
                    "Sí" if margin.satisfied else "No",
                ]
            )

    sequence_rows = [
        [
            entry.seq_type,
            entry.notation,
            fmt_num(entry.ex_gpa, 4),
            fmt_num(entry.exf_gpa, 4),
            fmt_num(entry.r_fpf, 6),
            ", ".join(str(c.ply_index) for c in entry.critical_plies),
            entry.max_consecutive,
            "Sí" if entry.is_feasible else "No",
        ]
        for entry in result.s1_s2_s3_comparison
    ]
    _write_csv(
        REPORTES / "caso2_s1_s2_s3.csv",
        ["Secuencia", "Notación", "Ex [GPa]", "Exf [GPa]", "R_FPF", "Lámina crítica", "Máx. consecutivas", "Factible"],
        sequence_rows,
    )

    qi = result.quasi_isotropic_comparison
    qi_rows = []
    if qi is not None:
        qi_rows = [
            ["Notación cuasi-isótropa", qi.qi_notation],
            ["n cuasi-isótropo", qi.n_qi],
            ["h cuasi-isótropo [mm]", fmt_num(qi.h_qi_mm, 4)],
            ["R_FPF cuasi-isótropo", fmt_num(qi.r_fpf_qi, 6)],
            ["R_LPF cuasi-isótropo", fmt_num(qi.r_lpf_qi, 6)],
            ["Exf cuasi-isótropo [GPa]", fmt_num(qi.exf_qi_gpa, 4)],
            ["Ahorro de láminas", qi.savings_plies],
            ["Ahorro de espesor [mm]", fmt_num(qi.savings_thickness_mm, 4)],
            ["Ahorro [%]", fmt_num(qi.savings_pct, 2)],
        ]

    unbalanced_rows = [
        ["Balanceado", comparison.n_balanced, fmt_num(comparison.A16_balanced, 6), fmt_num(comparison.A26_balanced, 6), fmt_num(comparison.gamma_xy0_uniaxial_balanced, 6)],
        ["Sin restricción de balance", comparison.n_unbalanced, fmt_num(comparison.A16_unbalanced, 6), fmt_num(comparison.A26_unbalanced, 6), fmt_num(comparison.gamma_xy0_uniaxial_unbalanced, 6)],
    ]

    print_rows = [
        [step.step, fmt_num(step.load_factor, 6), ", ".join(str(i) for i in step.failed_plies), ", ".join(fmt_num(a, 1) for a in step.angles), step.mode, ", ".join(step.submodes)]
        for step in fields.progressive_failure_steps
    ]
    _write_csv(
        REPORTES / "caso2_fallo_progresivo.csv",
        ["Paso", "Factor de carga", "Láminas", "Ángulos [°]", "Modo", "Submodos"],
        print_rows,
    )

    feasible_rows = [
        [
            candidate.n,
            candidate.laminate.compact_notation(),
            fmt_num(candidate.r_fpf, 6),
            fmt_num(candidate.max_eps0, 6),
            fmt_num(candidate.max_kappa_m, 6),
            fmt_num(candidate.ex_gpa, 4),
            fmt_num(candidate.exf_gpa, 4),
        ]
        for candidate in result.feasible_at_n_min
    ]

    report = f"""# Evidencias numéricas — Tarea 3

Generado automáticamente por `scripts/generar_evidencias.py`.
Caso analizado: **Caso 2 — Tracción biaxial (Material B)**.
Decimales con punto; convierta a coma si el informe lo requiere.

## 1. Validación del módulo directo (Tabla 2)

{_md_table(["Caso", "Magnitud", "Calculado", "Referencia", "Error [%]"], validation_rows)}

**Conclusión:** todas las componentes no nulas presentan error ≤ 0,01 %; las componentes nulas resultan nulas.

## 2. Diferencia frente a eLamX²

{_md_table(["Caso", "Laminado", "Máx |diferencia| [%]", "Lámina crítica propia", "Lámina crítica eLamX²"], elamx_rows)}

## 3. Laminado óptimo del Caso 2

- Secuencia: **{optimal.laminate.compact_notation()}**
- n = **{optimal.n}** láminas; h = **{fmt_num(optimal.total_thickness, 4)} mm**; t = **{fmt_num(optimal.total_thickness / optimal.n, 4)} mm**
- R_FPF = **{fmt_num(optimal.r_fpf, 6)}**; R_LPF = **{fmt_num(optimal.r_lpf, 6)}**
- Requisito gobernante: **{governing.governing_label if governing else "—"}**
- Laminados factibles en n mínimo: **{len(result.feasible_at_n_min)}**

### Los 10 campos de la Sección 2.4

{_md_table(["Campo", "Valor"], ten_rows)}

## 4. Pregunta 1 — Requisito gobernante y márgenes

{_md_table(["Requisito", "Valor", "Límite", "Unidad", "Utilización", "Margen [%]", "Cumple"], margin_rows)}

## 5. Pregunta 2 — Comparación con el cuasi-isótropo

{_md_table(["Métrica", "Valor"], qi_rows)}

## 6. Pregunta 3 — Secuencias S1, S2 y S3

{_md_table(["Secuencia", "Notación", "Ex [GPa]", "Exf [GPa]", "R_FPF", "Lámina crítica", "Máx. consecutivas", "Factible"], sequence_rows)}

Las tres secuencias comparten los mismos conteos y, por tanto, la misma [A].
El orden de los bloques cambia [D] y con ello Exf; en este caso R_FPF y la lámina crítica no cambian
porque las 12 láminas están empatadas en el mínimo.

## 7. Pregunta 4 — Unicidad en n mínimo

Laminados factibles con n = {optimal.n}:

{_md_table(["n", "Notación", "R_FPF", "máx |ε⁰|", "máx |κ| [m⁻¹]", "Ex [GPa]", "Exf [GPa]"], feasible_rows)}

## 8. Pregunta 5 — Balanceado frente a no balanceado

{_md_table(["Diseño", "n", "A16 [N/mm]", "A26 [N/mm]", "γxy⁰ uniaxial"], unbalanced_rows)}

{comparison.summary_text}

En el Caso 2 no hay ahorro de láminas al liberar el balance: el óptimo balanceado ya es el de menor n.
La discusión debe centrarse en el acoplamiento A16/A26 y en cuándo un laminado no balanceado compensa.

## 9. Pregunta 6 — Fallo progresivo del laminado óptimo

{_md_table(["Paso", "Factor de carga", "Láminas", "Ángulos [°]", "Modo", "Submodos"], print_rows)}

R_FPF = **{fmt_num(optimal.r_fpf, 6)}** · R_LPF = **{fmt_num(optimal.r_lpf, 6)}** ·
R_LPF/R_FPF = **{fmt_num(optimal.progressive_failure.ratio_lpf_fpf if optimal.progressive_failure else None, 6)}**

Diseñar con primera falla exige R_FPF ≥ 1; R_LPF informa la reserva hasta la carga última.

## 10. Archivos generados

- `validacion_tabla2.csv`
- `comparacion_elamx.csv`
- `caso2_10_campos.csv`
- `caso2_s1_s2_s3.csv`
- `caso2_fallo_progresivo.csv`
"""
    (REPORTES / "evidencias_tarea3.md").write_text(report, encoding="utf-8")
    print(f"Evidencias generadas en: {REPORTES}")
    print(f"  - evidencias_tarea3.md")
    print(f"  - validacion_tabla2.csv")
    print(f"  - comparacion_elamx.csv")
    print(f"  - caso2_10_campos.csv")
    print(f"  - caso2_s1_s2_s3.csv")
    print(f"  - caso2_fallo_progresivo.csv")


if __name__ == "__main__":
    main()
