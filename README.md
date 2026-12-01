# eLamX² Lite — Diseño de laminados

Aplicación web en **Python + Streamlit** para la Tarea 3 de Materiales Compuestos. Replica el flujo de trabajo de eLamX² (explorador lateral, editor de materiales, editor de laminado, cálculo de fuerzas, constantes de ingeniería) e incorpora el **fallo progresivo automático** y el **módulo inverso de diseño** de la consigna, todo en español.

Incluye únicamente las funcionalidades necesarias para la Tarea 3. No incorpora pandeo, vibración, cargas higrotérmicas, envolventes 3D ni criterios ajenos a la consigna.

---

## 1. Requisitos y ejecución

El entorno previsto es el `venv` del workspace (Python 3.12.9, Streamlit 1.63.0).

```powershell
cd "Tarea 03\elamx_lite"
..\..\venv\Scripts\streamlit.exe run app\main.py
```

La aplicación abre en `http://localhost:8501`. También puede ejecutarse desde la raíz del workspace:

```powershell
.\venv\Scripts\streamlit.exe run "Tarea 03\elamx_lite\app\main.py"
```

---

## 2. Flujo de trabajo

1. **Materiales** — elija Material A, B o V (Tabla 3) y edite E₁, E₂, ν₁₂, G₁₂, X, X′, Y, Y′, S, F12* y t. Los cambios se aplican en vivo.
2. **Laminado** — escriba la secuencia (`[0/90]s`, `[0/±45/90]s`, `[(±45)2/0/90]s`, …), active o desactive la simetría, fije t, el material y el criterio de falla. Revise [Q] y [Q̄]ₖ por lámina.
3. **Cálculo de fuerzas** — ingrese {N} y {M}; revise los bloques [A], [B], [D], la matriz [ABD] completa, {ε⁰}, {κ} y la tabla capa a capa con RF resaltado.
4. **Constantes de ingeniería** — propiedades efectivas de membrana y flexión con [ABD]⁻¹, con y sin Poisson.
5. **Fallo progresivo** — ejecute R_FPF → R_LPF con d = 10⁻³ y revise la secuencia de fallas.
6. **Diseño inverso** — cargue un caso de la Tabla 4, defina los requisitos y ejecute la búsqueda. Se muestran el laminado óptimo, S1/S2/S3, la comparación cuasi-isótropa, el requisito gobernante, la comparación balanceado/no balanceado y los 10 campos de la Sección 2.4.
7. **Validación** — contraste automático de V1, V2 y V3 con la Tabla 2 y con la salida de eLamX². Incluye un **editor de referencias (avanzado)** para pegar valores de eLamX²; se aplican solo a la sesión y no modifican los valores canónicos ni los tests.

La **precarga rápida** del panel lateral carga Materiales A/B/V, Validaciones V1–V3 y Casos 1–11 de la Tabla 4.

---

## 3. Unidades

| Magnitud | Unidad de la interfaz |
|---|---|
| E₁, E₂, G₁₂ | GPa (internamente MPa) |
| X, X′, Y, Y′, S | MPa |
| t, h | mm |
| Nx, Ny, Nxy | kN/m ≡ N/mm |
| Mx, My, Mxy | N·m/m ≡ N·mm/mm |
| Constantes efectivas | GPa |
| ε⁰ | ×10⁻³ (y % en los requisitos) |
| κ | m⁻¹ |

---

## 4. Pruebas

```powershell
cd "Tarea 03\elamx_lite"
..\..\venv\Scripts\python.exe -m pytest tests -q
```

Resultado esperado: **396 pruebas en verde**:

| Bloque | Pruebas | Qué cubre |
|---|---|---|
| Motor y E2E de referencia | 308 | CLT, falla, inverso, `.elamx`, Tablas 2–4 |
| Interfaz Streamlit | 36 | Flujo completo + 20 pruebas de cumplimiento |
| Estado de la interfaz | 15 | Unidades GPa→MPa, parseo y secuencias |
| Especificación | 37 | `.docx`, hashes, salidas crudas de eLamX², invariantes y rendimiento |

Comandos específicos:

```powershell
..\..\venv\Scripts\python.exe -m pytest tests\spec -q
..\..\venv\Scripts\python.exe -m pytest tests\e2e\test_ui_compliance.py -q
..\..\venv\Scripts\python.exe -m pytest tests -m performance -q
```

La suite contrasta el módulo directo con `Caso_2.elamx`, `validacion_elamx`, la Tabla 2 y las salidas crudas de eLamX² con tolerancia ≤ 0,01 %, reproduce R_FPF = 1,1504 y R_LPF = 6,0015 para el Caso 2 y resuelve los 11 casos de la Tabla 4.

---

## 5. Evidencias y manual

```powershell
..\..\venv\Scripts\python.exe scripts\generar_evidencias.py
..\..\venv\Scripts\python.exe scripts\drill_usabilidad.py --caso 7
```

- `reportes/evidencias_tarea3.md` y los CSV asociados: validación, 10 campos, márgenes, S1/S2/S3, cuasi-isótropo, balanceado/no balanceado y fallo progresivo.
- `reportes/aceptacion_usabilidad.md`: checklist del criterio 3 de la rúbrica.
- `Manual_de_uso_elamx_lite.md` y `.docx`: manual de uso (693 palabras, ~1,4 páginas).

---

## 6. Estructura

```
elamx_lite/
├── .streamlit/config.toml
├── app/
│   ├── main.py              # entrypoint: sidebar + 7 pestañas
│   ├── state.py             # estado, parseo, precargas y contexto CLT
│   ├── core/                # motor de cálculo (CLT, falla, inverso, I/O)
│   ├── components/          # formato, matrices y tablas
│   └── sections/            # materiales, laminado, cálculo, constantes,
│                            # fallo progresivo, diseño inverso y validación
├── tests/                   # unit + e2e + spec (pytest)
├── scripts/                 # generador de evidencias y drill de usabilidad
├── reportes/                # evidencias numéricas y checklist de aceptación
├── Manual_de_uso_elamx_lite.md/.docx
└── README.md
```

`Tarea 03\Herramienta_Tarea3\` se usa únicamente como referencia de solo lectura; la suite verifica que permanezca intacta.
