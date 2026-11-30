"""Integridad de los archivos de referencia de la Tarea 3.

Los hashes se fijaron al cerrar la implementación. Si la consigna, el caso de
eLamX² o las salidas de validación cambian, la prueba falla y obliga a revisar
los oráculos antes de volver a declarar el cumplimiento.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = [pytest.mark.spec, pytest.mark.reference]

TAREA03_DIR = Path(__file__).resolve().parents[3]

EXPECTED_SHA256: dict[str, str] = {
    "Tarea3_Diseño de Laminados.docx": "8296a2e733c075b829565fa7c522659468a453eceeafad96b62473372c15bad2",
    "Caso_2.elamx": "0a3067eeb167417791818ff31e95984574180c6874282ca6859514ca4f2db1d4",
    "Herramienta_Tarea3/validacion_elamx/V1.elamx": "eeee34d64ef1151605376fcd93df84b39f84ac386b95048cd3ea1a9d7b216ba1",
    "Herramienta_Tarea3/validacion_elamx/V2.elamx": "9948c3f42a11bfc2f29d42e0a50552360ed844bdc3492b1a6af2839d57c2f305",
    "Herramienta_Tarea3/validacion_elamx/V3.elamx": "6b9d207a61f67b3cea358c9c8b2afbc7bdeae7197e205b8b4e3ae3dc6e37e13e",
    "Herramienta_Tarea3/validacion_elamx/Caso2.elamx": "72e19a3c6ae9611dd6eec9afc0bb9cfaed166468bcf3ef28b43a819f16c04dfa",
    "Herramienta_Tarea3/validacion_elamx/comparacion_elamx.json": "16fb32376a04afdd0a47af20b1b20a5f9b8989567752075e3d444e4ddd9c65d1",
    "Herramienta_Tarea3/validacion_elamx/V1_salida_elamx.txt": "d8575f263adee502f9b713dc502d09ea275d9203ab18de3dc5cabd414bb893d6",
    "Herramienta_Tarea3/validacion_elamx/V2_salida_elamx.txt": "0e5afe983dc3ca17b1cf507cf2e7ab1722a8695ba6e96e1e2a4ea76786c88643",
    "Herramienta_Tarea3/validacion_elamx/V3_salida_elamx.txt": "334375c68e373241a70a2b8dbee2bf37bb1e57260c9899d6a226b2b952553af4",
    "Herramienta_Tarea3/validacion_elamx/Caso2_salida_elamx.txt": "72111d97d215203f1a1bdbcc33d99b48e0d82e6203a89d5ba8d177da1b5ecce3",
}


@pytest.mark.parametrize("relative_path,expected", sorted(EXPECTED_SHA256.items()))
def test_reference_file_hash(relative_path: str, expected: str) -> None:
    path = TAREA03_DIR / relative_path
    assert path.exists(), f"Falta el archivo de referencia: {path}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == expected, (
        f"El archivo de referencia '{relative_path}' cambió. "
        "Revise los oráculos y actualice el manifiesto solo si el cambio es intencional."
    )


def test_reference_files_exist_and_are_non_empty() -> None:
    for relative_path in EXPECTED_SHA256:
        path = TAREA03_DIR / relative_path
        assert path.exists() and path.stat().st_size > 0, f"Referencia vacía: {path}"
