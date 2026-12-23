"""«¿Cuántos productos…?» cuenta productos aunque la IA cuente filas de otra tabla."""

from pathlib import Path

import pytest
import yaml

from app.agent.counts import count_distinct
from app.semantic.schema import SemanticModel, parse_semantic_model

ROOT = Path(__file__).parents[3]
LOW = "existencias < minimo"
QUESTION = "¿Cuántos productos están por debajo del stock mínimo en alguna bodega?"


def _model(name: str) -> SemanticModel:
    path = ROOT / "examples" / name / "semantic-model.yaml"
    return parse_semantic_model(yaml.safe_load(path.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    return _model("omnicanal")


@pytest.mark.parametrize(
    ("sql", "fixed"),
    [
        (
            f"SELECT COUNT(*) FROM inventario WHERE {LOW}",
            f"SELECT COUNT(DISTINCT producto_id) FROM inventario WHERE {LOW}",
        ),
        (
            f"SELECT COUNT(producto_id) AS n FROM inventario WHERE {LOW}",
            f"SELECT COUNT(DISTINCT producto_id) AS n FROM inventario WHERE {LOW}",
        ),
        (
            "SELECT p.marca, COUNT(*) AS n FROM productos AS p JOIN inventario AS i "
            f"ON i.producto_id = p.id WHERE {LOW} GROUP BY p.marca ORDER BY COUNT(*) DESC",
            "SELECT p.marca, COUNT(DISTINCT p.id) AS n FROM productos AS p JOIN inventario AS i "
            f"ON i.producto_id = p.id WHERE {LOW} GROUP BY p.marca ORDER BY COUNT(DISTINCT p.id) "
            "DESC",
        ),
    ],
)
def test_cuenta_cada_producto_una_vez(model: SemanticModel, sql: str, fixed: str) -> None:
    assert count_distinct(sql, model, QUESTION, "sqlite") == fixed


@pytest.mark.parametrize(
    ("question", "sql"),
    [
        (QUESTION, "SELECT COUNT(DISTINCT producto_id) FROM inventario"),
        (QUESTION, "SELECT COUNT(*) FROM productos WHERE activo = 1"),
        (QUESTION, "SELECT COUNT(*) FROM (SELECT producto_id FROM inventario GROUP BY 1) AS t"),
        (QUESTION, "SELECT producto_id, COUNT(*) FROM inventario GROUP BY producto_id"),
        (
            QUESTION,
            "SELECT p.nombre, COUNT(*) FROM productos AS p JOIN inventario AS i "
            "ON i.producto_id = p.id GROUP BY p.nombre",
        ),
        (QUESTION, "SELECT COUNT(*) FROM inventario GROUP BY bodega_id HAVING COUNT(*) > 3"),
        ("¿Cuántas filas de inventario hay de productos?", "SELECT COUNT(*) FROM inventario"),
        ("Productos bajo el mínimo", "SELECT COUNT(*) FROM inventario"),
        (QUESTION, "SELECT ("),
    ],
)
def test_no_toca_lo_demas(model: SemanticModel, question: str, sql: str) -> None:
    assert count_distinct(sql, model, question, "sqlite") == sql


@pytest.mark.parametrize("name", ["ventas", "omnicanal"])
def test_no_cambia_ninguna_consulta_de_los_sets_dorados(name: str) -> None:
    semantic, checked = _model(name), 0
    for path in (ROOT / "evals" / name / "casos").glob("*.yaml"):
        for case in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            if sql := (case.get("expect") or {}).get("sql"):
                checked += 1
                assert count_distinct(sql, semantic, case["question"], "sqlite") == sql, case["id"]
    assert checked > 50
