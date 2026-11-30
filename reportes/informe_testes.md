# Informe de testeo — Tarea 3

**Fecha:** 30 de noviembre de 2026
**Alcance:** `Tarea 03/elamx_lite` y contraste contra `Tarea3_Diseño de Laminados.docx`, `Caso_2.elamx` y `validacion_elamx`.
**Resultado global:** **396/396 pruebas en verde** (120,7 s).

## 1. Composición de la suite

| Bloque | Pruebas | Resultado |
|---|---|---|
| Motor CLT, falla, inverso, `.elamx` y E2E de referencia | 308 | PASS |
| Interfaz Streamlit (flujo original) | 16 | PASS |
| Estado de la interfaz | 15 | PASS |
| Especificación, oráculo e invariantes | 37 | PASS |
| Cumplimiento UI (nuevas) | 20 | PASS |
| **Total** | **396** | **PASS** |

## 2. Trazabilidad consigna → pruebas

| Cláusula | Pruebas principales | Estado |
|---|---|---|
| 2.1 Entradas | `test_docx_tabla3_materiales_a_y_b`, `test_docx_tabla4_los_11_casos_de_diseno`, f1, f2, f3, f4 | PASS |
| 2.2.1 [Q] y [Q̄]ₖ | f4_01, f4_02 | PASS |
| 2.2.2 [A], [B], [D] | f4_03, f4_04 | PASS |
| 2.2.3 {ε⁰}, {κ} | f4_05–f4_08 | PASS |
| 2.2.4 Tensiones sup/inf x–y y 1–2 | `test_raw_elamx_local_layer_table`, `test_local_and_global_stress_consistency` | PASS |
| 2.2.5 Tsai-Wu, R_FPF y lámina crítica | f5, `test_raw_elamx_first_ply_failure_rf` | PASS |
| 2.2.6 Constantes con [D] completa | f6_01–f6_05 | PASS |
| 2.2 Fallo progresivo | f7, `test_progressive_failure_is_deterministic` | PASS |
| 2.3 Espacio de diseño | f8_01–f8_07, 11 casos paramétricos | PASS |
| 2.3 Búsqueda y mayor R | `test_optimal_is_max_r_among_feasible_at_n_min`, `test_docx_tabla1_secuencias_s1_s2_s3` | PASS |
| 2.3 Paso 5 | f8_08/f8_09, t2_f8_02–t2_f8_05 | PASS |
| 2.4 Usabilidad y 10 campos | `test_ten_mandatory_fields_in_inverse_view`, `test_ten_mandatory_fields_in_progressive_failure_view` | PASS |
| 3 Validación V1–V3 y eLamX² | f9, `test_raw_elamx_global_strains_and_curvatures`, `test_validation_tab_matches_tabla2_and_elamx`, `test_docx_tabla2_casos_v1_v2_v3` | PASS |
| 4 Tablas 3 y 4, R ≥ 1 | f1, `test_docx_tabla3`, `test_docx_tabla4`, `test_all_11_tabla4_cases_through_ui` | PASS |
| 5 Seis preguntas de análisis | f9, `test_question5_comparison_and_load_optimal`, `reportes/evidencias_tarea3.md` | PASS |
| 6 Entregables | Manual, evidencias y checklist de usabilidad | Parcial |
| 7 Rúbrica | Matriz de la sección 5 | Parcial |

## 3. Gates de aceptación

| Gate | Criterio | Evidencia | Estado |
|---|---|---|---|
| G1 Numérico | ≤ 0,01 % en V1/V2/V3/Caso2 | `reportes/validacion_tabla2.csv`; máximo observado 0,000111 % | PASS |
| G1 Fallo progresivo | V3: 1,5984 → 2,2848 → 3,0184 | f7 y evidencia | PASS |
| G2 Inverso | 11/11 con n de la Tabla 4 | n = 16, 12, 12, 12, 14, 10, 12, 16, 14, 10, 14 | PASS |
| G2 Restricciones | Simétrico, balanceado, ≥10 %, ≤4, n par | f8, 11 casos | PASS |
| G3 Interfaz | 36 pruebas UI, español, sin herramientas ajenas | Suite UI + f1 | PASS |
| G4 Usabilidad | Drill ≤10 min y manual ≤2 páginas | Drill automatizado 6,77 s; manual 693 palabras | PASS (proxy) / PENDIENTE (humano) |
| G5 Integridad | Referencias y `Herramienta_Tarea3` sin cambios | `test_reference_file_hash`, `test_t4_e2e_08` | PASS |
| G5 Entregables | Manual, evidencias, informe y presentación | Manual y evidencias listos; informe/presentación del usuario | PARCIAL |

## 4. Evidencias generadas

- `reportes/evidencias_tarea3.md`
- `reportes/validacion_tabla2.csv`
- `reportes/comparacion_elamx.csv`
- `reportes/caso2_10_campos.csv`
- `reportes/caso2_s1_s2_s3.csv`
- `reportes/caso2_fallo_progresivo.csv`
- `reportes/aceptacion_usabilidad.md`
- `reportes/drill_usabilidad.json`
- `Manual_de_uso_elamx_lite.md` y `.docx`

## 5. Limitaciones y pendientes

1. La medición del drill de usabilidad con una persona ajena a la herramienta debe registrarse en `reportes/aceptacion_usabilidad.md` antes de la presentación. El proxy automatizado ya valida el flujo y los tiempos de cómputo.
2. El informe (≤10 páginas) y la presentación (≤4 diapositivas, ≤5 min) son entregables del usuario; el paquete de evidencias aporta los valores numéricos de las Secciones 3, 4 y 5.
3. El contraste con eLamX² para el caso de diseño se apoya en la salida validada de Caso 2. Para otro caso, exporte el laminado a `.elamx` y ejecute el contraste externo.

## 6. Reproducción

```powershell
cd "Tarea 03\elamx_lite"
..\..\venv\Scripts\python.exe -m pytest tests -q
..\..\venv\Scripts\python.exe -m pytest tests\spec -q
..\..\venv\Scripts\python.exe -m pytest tests\e2e\test_ui_compliance.py -q
..\..\venv\Scripts\python.exe scripts\generar_evidencias.py
..\..\venv\Scripts\python.exe scripts\drill_usabilidad.py --caso 7
```
