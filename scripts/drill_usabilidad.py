# Implements: T-ACCEPT-01 — drill automatizado de usabilidad (proxy del profesor)
"""Recorre un caso de la Tabla 4 como lo haría el profesor y registra los tiempos.

Uso:
    cd "Tarea 03\\elamx_lite"
    ..\\..\\venv\\Scripts\\python.exe scripts\\drill_usabilidad.py --caso 7
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

from streamlit.testing.v1 import AppTest  # noqa: E402
from tests.e2e._ui_helpers import (  # noqa: E402
    all_main_text,
    collect_widgets,
    find_widget,
    normalize_text,
    preload_case,
)


def run_drill(case_id: int) -> dict[str, float | int]:
    timings: dict[str, float | int] = {}

    start = time.perf_counter()
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=120)
    at.run()
    timings["boot"] = time.perf_counter() - start
    assert not at.exception

    start = time.perf_counter()
    preload_case(at, f"caso {case_id}", select_tokens=("caso", "tabla 4", "precarga"))
    timings["preload"] = time.perf_counter() - start

    start = time.perf_counter()
    find_widget(collect_widgets(at, "button"), "diseno inverso").click().run()
    timings["inverse"] = time.perf_counter() - start
    assert not at.exception and not at.error

    start = time.perf_counter()
    text = normalize_text(all_main_text(at))
    assert "s1" in text and "s2" in text and "s3" in text
    n_metric = next(metric for metric in at.metric if "laminas" in normalize_text(metric.label))
    timings["read_results"] = time.perf_counter() - start
    timings["n"] = int(float(n_metric.value))

    start = time.perf_counter()
    find_widget(collect_widgets(at, "button"), "fallo progresivo").click().run()
    timings["progressive_failure"] = time.perf_counter() - start
    assert not at.exception

    start = time.perf_counter()
    frames = [element.value for element in at.dataframe if hasattr(element.value, "columns")]
    validation = [frame for frame in frames if "Magnitud" in frame.columns and "Estado" in frame.columns]
    assert len(validation) == 3
    timings["validation"] = time.perf_counter() - start

    timings["total"] = sum(
        float(timings[key])
        for key in ("boot", "preload", "inverse", "read_results", "progressive_failure", "validation")
    )
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caso", type=int, default=7, help="Caso de la Tabla 4 (1–11)")
    args = parser.parse_args()

    timings = run_drill(args.caso)
    print(f"Drill de usabilidad — Caso {args.caso}")
    for key in ("boot", "preload", "inverse", "read_results", "progressive_failure", "validation", "total"):
        print(f"  {key:22s}: {float(timings[key]):6.2f} s")
    print(f"  n obtenido            : {timings['n']}")

    output = ROOT / "reportes" / "drill_usabilidad.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"caso": args.caso, **timings}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Resultado guardado en: {output}")


if __name__ == "__main__":
    main()
