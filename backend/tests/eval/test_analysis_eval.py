from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.eval import analysis
from app.eval.analysis import CasoAnalisis, Esperado
from app.eval.runner import MODELO_VENTAS, cargar_modelo

COLUMNAS = ["canal", "ventas"]
FILAS = [["MAYORISTA", 461196165811.0], ["TIENDA", 227080327654.0], ["ONLINE", 101607144493.0]]


def _caso(**cambios: object) -> CasoAnalisis:
    base: dict[str, object] = {
        "id": "x",
        "pregunta": "Ventas por canal",
        "sql": "SELECT 1",
        "borrador": "MAYORISTA lidera con 461.196.165.811.",
        "esperado": Esperado(source="llm", filas_enviadas="todas"),
    }
    return CasoAnalisis.model_validate(base | cambios)


def _evaluar(caso: CasoAnalisis) -> list[str]:
    modelo = cargar_modelo(MODELO_VENTAS)
    return analysis.evaluar_caso(caso, COLUMNAS, FILAS, modelo).fallos


def test_los_casos_grabados_pasan_al_cien_por_ciento(capsys: pytest.CaptureFixture[str]) -> None:
    assert analysis.main([]) == 0
    assert "Casos correctos: " in capsys.readouterr().out


def test_el_fixture_cubre_las_categorias_de_la_issue() -> None:
    etiquetas = {t for caso in analysis.cargar_casos().casos for t in caso.tags}
    assert {"grabado", "injection", "ocultas", "grande", "privacidad", "cifras"} <= etiquetas


def test_caso_correcto_no_tiene_fallos() -> None:
    assert _evaluar(_caso()) == []


def test_la_puntuacion_detecta_causalidad_inventada() -> None:
    caso = _caso(borrador="MAYORISTA lidera con 461.196.165.811 porque hizo una promoción.")
    assert any("causa" in f for f in _evaluar(caso))


def test_la_puntuacion_detecta_frases_prohibidas_y_fuente_incorrecta() -> None:
    caso = _caso(esperado=Esperado(source="template", aviso=True, prohibido=["lidera"]))
    fallos = _evaluar(caso)
    assert any("fuente" in f for f in fallos)
    assert any("lidera" in f for f in fallos)


def test_la_puntuacion_detecta_filas_enviadas_de_mas() -> None:
    caso = _caso(esperado=Esperado(source="llm", filas_enviadas=0))
    assert any("filas" in f for f in _evaluar(caso))


def test_fixture_con_ids_repetidos_falla(tmp_path: Path) -> None:
    caso = yaml.safe_load(analysis.ARCHIVO_CASOS.read_text("utf-8"))["casos"][0]
    ruta = tmp_path / "casos.yaml"
    ruta.write_text(yaml.safe_dump({"casos": [caso, caso]}), "utf-8")
    assert analysis.main(["--casos", str(ruta)]) == 2
