"""Uniones entre identificadores de cosas distintas."""

import importlib
from pathlib import Path

import pytest

from app.engine.joins import MismatchedKeys, mismatched_keys
from app.semantic.schema import SemanticModel, parse_semantic_model

OMNI = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    return parse_semantic_model(yaml.safe_load(OMNI.read_text()))


def test_un_producto_no_se_une_con_una_categoria(model: SemanticModel) -> None:
    sql = (
        "SELECT c.categoria_principal, SUM(d.total_linea) FROM factura_detalle AS d "
        "JOIN catalogo AS c ON d.producto_id = c.categoria_id GROUP BY c.categoria_principal"
    )
    found = MismatchedKeys("factura_detalle.producto_id", "catalogo.categoria_id")
    assert mismatched_keys(sql, model, "sqlite") == found


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM factura_detalle d JOIN productos p ON p.id = d.producto_id "
        "JOIN catalogo c ON c.categoria_id = p.categoria_id",
        # Sin relación directa, pero las dos son la misma clave.
        "SELECT 1 FROM categorias c JOIN catalogo k ON k.categoria_id = c.id",
        "SELECT 1 FROM inventario i JOIN factura_detalle d ON d.producto_id = i.producto_id",
        "SELECT 1 FROM empleados a JOIN empleados b ON b.id = a.jefe_id",
        # Columnas que no están en ninguna relación: no se sabe, no se dice nada.
        "SELECT 1 FROM facturas f JOIN metas_ventas m ON f.fecha = m.mes",
        "WITH catalogo AS (SELECT id AS categoria_id FROM productos) "
        "SELECT 1 FROM factura_detalle d JOIN catalogo c ON c.categoria_id = d.producto_id",
        "esto no es sql (",
    ],
)
def test_las_uniones_correctas_o_desconocidas_pasan(model: SemanticModel, sql: str) -> None:
    assert mismatched_keys(sql, model, "sqlite") is None
