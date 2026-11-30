# Evidencias numéricas — Tarea 3

Generado automáticamente por `scripts/generar_evidencias.py`.
Caso analizado: **Caso 2 — Tracción biaxial (Material B)**.
Decimales con punto; convierta a coma si el informe lo requiere.

## 1. Validación del módulo directo (Tabla 2)

| Caso | Magnitud | Calculado | Referencia | Error [%] |
|---|---|---|---|---|
| V1 | εx⁰ [×10⁻³] | 1.482609 | 1.482609 | 0 |
| V1 | εy⁰ [×10⁻³] | -0.042360 | -0.042360 | 0 |
| V1 | γxy⁰ [×10⁻³] | 0 | 0 | — |
| V1 | κx [m⁻¹] | 0 | 0 | — |
| V1 | κy [m⁻¹] | 0 | 0 | — |
| V1 | κxy [m⁻¹] | 0 | 0 | — |
| V1 | Ex [GPa] | 84.310827 | 84.310827 | 0.000000 |
| V1 | Exf [GPa] | 141.423070 | 141.423070 | 0.000000 |
| V1 | Eyf [GPa] | 27.081013 | 27.081014 | 0.000000 |
| V2 | εx⁰ [×10⁻³] | 0 | 0 | — |
| V2 | εy⁰ [×10⁻³] | 0 | 0 | — |
| V2 | γxy⁰ [×10⁻³] | 0 | 0 | — |
| V2 | κx [m⁻¹] | 2.947583 | 2.947583 | 0 |
| V2 | κy [m⁻¹] | -1.658281 | -1.658281 | 0 |
| V2 | κxy [m⁻¹] | -0.714338 | -0.714338 | 0 |
| V2 | Ex [GPa] | 64.853961 | 64.854000 | 0.000060 |
| V2 | Exf [GPa] | 117.798976 | 117.798976 | 0.000000 |
| V2 | Eyf [GPa] | 14.554178 | 14.554178 | 0.000000 |
| V3 | εx⁰ [×10⁻³] | 3.082546 | 3.082546 | 0 |
| V3 | εy⁰ [×10⁻³] | -0.959531 | -0.959531 | 0 |
| V3 | γxy⁰ [×10⁻³] | 0 | 0 | — |
| V3 | κx [m⁻¹] | 0 | 0 | — |
| V3 | κy [m⁻¹] | 0 | 0 | — |
| V3 | κxy [m⁻¹] | 0 | 0 | — |
| V3 | Ex [GPa] | 54.067852 | 54.067852 | 0.000000 |
| V3 | Exf [GPa] | 89.742534 | 89.742534 | 0.000000 |
| V3 | Eyf [GPa] | 21.978855 | 21.978855 | 0.000000 |
| V3 | R_FPF | 1.598408 | 1.598408 | 0.000000 |
| V3 | R_LPF | 3.018376 | 3.018376 | 0.000015 |

**Conclusión:** todas las componentes no nulas presentan error ≤ 0,01 %; las componentes nulas resultan nulas.

## 2. Diferencia frente a eLamX²

| Caso | Laminado | Máx \|diferencia\| [%] | Lámina crítica propia | Lámina crítica eLamX² |
|---|---|---|---|---|
| V1 | [0/90]s | 0.000000 | — | — |
| V2 | [0/±45]s | 0.000000 | — | — |
| V3 | [0/±45/90]s | 0.000111 | 4 | 4 |
| Caso2 | [(±45)_2/0/90]s | 0.000086 | 1 | 1 |

## 3. Laminado óptimo del Caso 2

- Secuencia: **[(±45)₂/0/90]s**
- n = **12** láminas; h = **3.0000 mm**; t = **0.2500 mm**
- R_FPF = **1.150449**; R_LPF = **6.001500**
- Requisito gobernante: **Resistencia (R_FPF)**
- Laminados factibles en n mínimo: **6**

### Los 10 campos de la Sección 2.4

| Campo | Valor |
|---|---|
| 1. Secuencia de apilamiento | [(±45)₂/0/90]s |
| 2. Número de láminas | 12 |
| 3. Espesor total [mm] | 3.0000 |
| 4. Propiedades efectivas | Ex=17.7151; Ey=17.7151; Gxy=8.8813; nuxy=0.3753; Exf=13.3751; Eyf=12.7643; Gxyf=10.8467; nuxyf=0.5430 |
| 5. {ε⁰} [×10⁻³] | 2.9388, 2.9388, 0 |
| 6. {κ} [m⁻¹] | 0, 0, 0 |
| 7. R_FPF | 1.150449 |
| 8. Lámina crítica | 1 (45.0°), 2 (-45.0°), 3 (45.0°), 4 (-45.0°), 5 (0°), 6 (90.0°), 7 (90.0°), 8 (0°), 9 (-45.0°), 10 (45.0°), 11 (-45.0°), 12 (45.0°) |
| 9. R_LPF | 6.001500 |
| 10. Secuencia de fallas | paso 1: R=1.1504, láminas=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], modo=matriz; paso 2: R=6.0015, láminas=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], modo=fibra |

## 4. Pregunta 1 — Requisito gobernante y márgenes

| Requisito | Valor | Límite | Unidad | Utilización | Margen [%] | Cumple |
|---|---|---|---|---|---|---|
| Resistencia (R_FPF) | 1.1504 | 1.0000 | - | 0.8692 | 15.04 | Sí |
| Deformación máx. \|ε⁰\| | 0.2939 | 0.5000 | % | 0.5878 | 41.22 | Sí |

## 5. Pregunta 2 — Comparación con el cuasi-isótropo

| Métrica | Valor |
|---|---|
| Notación cuasi-isótropa | [0/±45/90/0/±45/90]s |
| n cuasi-isótropo | 16 |
| h cuasi-isótropo [mm] | 4.0000 |
| R_FPF cuasi-isótropo | 1.533932 |
| R_LPF cuasi-isótropo | 8.002000 |
| Exf cuasi-isótropo [GPa] | 24.0113 |
| Ahorro de láminas | 4 |
| Ahorro de espesor [mm] | 1.0000 |
| Ahorro [%] | 25.00 |

## 6. Pregunta 3 — Secuencias S1, S2 y S3

| Secuencia | Notación | Ex [GPa] | Exf [GPa] | R_FPF | Lámina crítica | Máx. consecutivas | Factible |
|---|---|---|---|---|---|---|---|
| S1 | [(±45)₂/0/90]s | 17.7151 | 13.3751 | 1.150449 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 2 | Sí |
| S2 | [0/(±45)₂/90]s | 17.7151 | 24.2760 | 1.150449 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 2 | Sí |
| S3 | [90/(±45)₂/0]s | 17.7151 | 13.0099 | 1.150449 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 2 | Sí |

Las tres secuencias comparten los mismos conteos y, por tanto, la misma [A].
El orden de los bloques cambia [D] y con ello Exf; en este caso R_FPF y la lámina crítica no cambian
porque las 12 láminas están empatadas en el mínimo.

## 7. Pregunta 4 — Unicidad en n mínimo

Laminados factibles con n = 12:

| n | Notación | R_FPF | máx \|ε⁰\| | máx \|κ\| [m⁻¹] | Ex [GPa] | Exf [GPa] |
|---|---|---|---|---|---|---|
| 12 | [(±45)₂/0/90]s | 1.150449 | 0.002939 | 0 | 17.7151 | 13.3751 |
| 12 | [±45/0₂/90₂]s | 1.150449 | 0.002939 | 0 | 21.8425 | 19.9284 |
| 12 | [0/(±45)₂/90]s | 1.150449 | 0.002939 | 0 | 17.7151 | 24.2760 |
| 12 | [0₂/±45/90₂]s | 1.150449 | 0.002939 | 0 | 21.8425 | 32.0860 |
| 12 | [90/(±45)₂/0]s | 1.150449 | 0.002939 | 0 | 17.7151 | 13.0099 |
| 12 | [90₂/±45/0₂]s | 1.150449 | 0.002939 | 0 | 21.8425 | 12.6819 |

## 8. Pregunta 5 — Balanceado frente a no balanceado

| Diseño | n | A16 [N/mm] | A26 [N/mm] | γxy⁰ uniaxial |
|---|---|---|---|---|
| Balanceado | 12 | 0 | 0 | 0 |
| Sin restricción de balance | 12 | 0 | 0 | 0 |

Balanceado: n=12 (A16=0, A26=9.09e-13); Sin balance: n=12 (A16=0, A26=9.09e-13, γxy⁰_uniaxial=2.410e-20).

En el Caso 2 no hay ahorro de láminas al liberar el balance: el óptimo balanceado ya es el de menor n.
La discusión debe centrarse en el acoplamiento A16/A26 y en cuándo un laminado no balanceado compensa.

## 9. Pregunta 6 — Fallo progresivo del laminado óptimo

| Paso | Factor de carga | Láminas | Ángulos [°] | Modo | Submodos |
|---|---|---|---|---|---|
| 1 | 1.150449 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 45.0, -45.0, 45.0, -45.0, 0, 90.0, 90.0, 0, -45.0, 45.0, -45.0, 45.0 | matriz | Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción, Matriz Tracción |
| 2 | 6.001500 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 45.0, -45.0, 45.0, -45.0, 0, 90.0, 90.0, 0, -45.0, 45.0, -45.0, 45.0 | fibra | Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción, Fibra Tracción |

R_FPF = **1.150449** · R_LPF = **6.001500** ·
R_LPF/R_FPF = **5.216659**

Diseñar con primera falla exige R_FPF ≥ 1; R_LPF informa la reserva hasta la carga última.

## 10. Archivos generados

- `validacion_tabla2.csv`
- `comparacion_elamx.csv`
- `caso2_10_campos.csv`
- `caso2_s1_s2_s3.csv`
- `caso2_fallo_progresivo.csv`
