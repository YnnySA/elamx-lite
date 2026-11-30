# Manual de uso — eLamX² Lite

Herramienta de cálculo para la Tarea 3: módulo directo de Teoría Clásica de Laminados, fallo progresivo y diseño inverso de laminados. Interfaz en español, inspirada en eLamX².

## 1. Requisitos y ejecución

Use el entorno venv del workspace (Python 3.12, Streamlit 1.63):

```powershell
cd "Tarea 03\elamx_lite"
..\..\venv\Scripts\streamlit.exe run app\main.py
```

La app abre en http://localhost:8501. El caso del grupo (Caso 2) queda cargado al iniciar.

## 2. Interfaz

El panel lateral es el explorador: materiales A/B/V, laminados, precarga de casos de la Tabla 2 y Tabla 4, importación/exportación .elamx y guía rápida. El área central tiene siete pestañas:

1. Materiales
2. Laminado
3. Cálculo de fuerzas
4. Constantes de ingeniería
5. Fallo progresivo
6. Diseño inverso
7. Validación (Tabla 2)

## 3. Ingreso de datos

**Materiales.** Elija A, B o V o edite sus propiedades. Módulos E1, E2 y G12 en GPa; resistencias X, X′, Y, Y′ y S en MPa; espesor de lámina t en mm; F12* = −0,5. Las cinco resistencias se ingresan juntas o se dejan todas vacías (Material V). Los cambios se aplican automáticamente; «Restaurar predefinido» recupera la Tabla 3.

**Laminado.** Escriba la secuencia desde la cara exterior hacia el plano medio: [0/90]s, [0/±45/90]s, [(±45)2/0/90]s, [90_2]s. Active «Laminado simétrico» si no usa el sufijo s. Fije el espesor de lámina, el material y el criterio de falla (Tsai-Wu, Máxima Tensión o Tsai-Hill). Revise la tabla de láminas y las matrices [Q] y [Q̄]ₖ.

**Cargas.** En «Cálculo de fuerzas» ingrese Nx, Ny, Nxy en kN/m y Mx, My, Mxy en N·m/m. Valores no numéricos muestran un mensaje y se conserva el último valor válido.

**Requisitos.** En «Diseño inverso» ingrese R mínimo, máx |ε⁰| en %, máx |κ| en m⁻¹ y rigideces mínimas Ex/Exf en GPa. Deje vacío el requisito que no aplique.

## 4. Ejecución y lectura de resultados

**Módulo directo.** La pestaña «Cálculo de fuerzas» muestra {ε⁰}, {κ}, los bloques [A], [B], [D], la matriz [ABD] completa y la tabla capa a capa con tensiones globales (x–y) y locales (1–2), en caras superior e inferior. Las filas con RF < 1 se resaltan. Se listan todas las láminas críticas empatadas.

**Constantes.** «Constantes de ingeniería» muestra Ex, Ey, Gxy, νxy, Exf, Eyf, Gxyf y νxyf en GPa, con [D] completa. Si el laminado es asimétrico, se avisa y se usa [ABD]⁻¹.

**Fallo progresivo.** Pulse «Ejecutar fallo progresivo». Se muestran R_FPF, R_LPF, la relación y la secuencia de fallas (paso, lámina, ángulo, modo y factor). Si todas las láminas fallan por matriz con σ1 ≈ 0, se informa R_LPF = ∞.

**Diseño inverso.** Pulse «Ejecutar diseño inverso». Se muestran n, secuencia, espesor, propiedades efectivas, {ε⁰}, {κ}, R_FPF, láminas críticas, R_LPF y la secuencia de fallas; además, los 10 campos de la Sección 2.4, el requisito gobernante y sus márgenes, el barrido por n, la comparación S1/S2/S3, el cuasi-isótropo y la comparación balanceado/no balanceado (Pregunta 5). «Cargar laminado óptimo en el editor» lleva el resultado al módulo directo.

## 5. Validación

La pestaña «Validación (Tabla 2)» contrasta V1, V2 y V3 con la referencia y con eLamX². El criterio de cierre es error ≤ 0,01 % en componentes no nulas; las componentes nulas deben resultar nulas. V3 incluye R_FPF, R_LPF y la secuencia de fallas.

## 6. Importar y exportar

El panel lateral permite importar un proyecto .elamx y exportar el estado actual. La exportación conserva materiales, laminado y cargas para contrastar con eLamX².

## 7. Solución de problemas

- **«Propiedades del material inválidas»**: revise módulos y t > 0, estabilidad de Poisson y las cinco resistencias.
- **«Secuencia de apilamiento inválida»**: use / entre bloques, paréntesis balanceados y s solo al final.
- **No se calcula R**: el material no tiene resistencias (Material V).
- **El inverso no ejecuta**: el material debe tener X, X′, Y, Y′ y S, y R mínimo debe ser > 0.

## 8. Unidades

GPa para módulos y constantes efectivas; MPa para resistencias; mm para espesores; kN/m y N·m/m para cargas; ×10⁻³ para ε⁰ y m⁻¹ para κ.

Versión del 30 de noviembre de 2026. El detalle técnico y las pruebas están en README.md y en la carpeta reportes/.
