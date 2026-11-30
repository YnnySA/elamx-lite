# Aceptación de usabilidad — Tarea 3

## Objetivo

Verificar el criterio 3 de la rúbrica: una persona puede ejecutar otro caso de la Tabla 4 sin editar código ni fórmulas, siguiendo solo el manual, en **≤ 10 minutos**, con entradas, cálculo y resultados separados.

## Materiales

- Aplicación: `Tarea 03/elamx_lite`, ejecutada con el `venv`.
- Manual: `Manual_de_uso_elamx_lite.md` / `.docx` (693 palabras; ~1,4 páginas).
- Caso de prueba sugerido: **Caso 7 — Flexión biaxial, Material B, máx |κ| ≤ 1,5 m⁻¹**.
- Cronómetro y capturas de pantalla.

## Resultado del drill automatizado (proxy)

Ejecutado con `scripts/drill_usabilidad.py --caso 7` el 30/11/2026:

| Etapa | Tiempo |
|---|---|
| Arranque de la app | 3,64 s |
| Precarga del Caso 7 | 0,62 s |
| Diseño inverso | 0,51 s |
| Lectura de resultados | 1,55 s |
| Fallo progresivo | 0,33 s |
| Validación V1–V3 | 0,13 s |
| **Total automatizado** | **6,77 s** |

- n obtenido: **12**.
- Sin excepciones ni errores.
- La comparación S1/S2/S3 y la tabla de validación se renderizaron correctamente.

> El drill automatizado valida el flujo y los tiempos de cómputo. La medición con una persona ajena a la herramienta debe registrarse en la tabla siguiente antes de la presentación.

## Checklist humano (profesor)

| # | Paso | Tiempo objetivo | Tiempo real | ¿OK? |
|---|---|---|---|---|
| 1 | Abrir la app y ubicar el panel lateral | 0:30 | | |
| 2 | Preload del Caso 7 y verificación de cargas | 0:45 | | |
| 3 | Ejecutar «Diseño inverso» | 0:30 | | |
| 4 | Leer n, h, secuencia y los 10 campos | 1:30 | | |
| 5 | Ejecutar «Fallo progresivo» y leer R_FPF/R_LPF | 0:45 | | |
| 6 | Revisar la pestaña Validación (V1–V3) | 1:00 | | |
| 7 | Exportar el proyecto `.elamx` | 0:30 | | |
| — | **Total** | **≤ 10:00** | | |

## Criterios de aceptación

- [ ] El usuario completa el flujo sin editar código ni fórmulas.
- [ ] Entradas, cálculo y resultados están en pestañas separadas.
- [ ] El manual basta para ingresar datos y leer los resultados.
- [ ] No aparecen excepciones ni mensajes en inglés.
- [ ] El tiempo total es ≤ 10 minutos.

## Registro

| Fecha | Evaluador | Caso | Tiempo total | Observaciones |
|---|---|---|---|---|
| | | Caso 7 | | |

Firma: ______________________________
