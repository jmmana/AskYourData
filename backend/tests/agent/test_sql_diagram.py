import copy
import importlib
from pathlib import Path
from typing import Any

import pytest

from app.agent.sql_diagram import describe_sql
from app.semantic.schema import SemanticModel, parse_semantic_model

EXAMPLE = Path(__file__).parents[3] / "examples" / "ventas" / "semantic-model.yaml"

POR_SUCURSAL = (
    'SELECT sucursales.nombre AS "sucursales.nombre", '
    "SUM(ventas_mensuales.total_ventas) AS ventas_netas FROM ventas_mensuales "
    "INNER JOIN sucursales ON sucursales.id = ventas_mensuales.sucursal_id "
    "WHERE ventas_mensuales.mes >= '2026-01-01' GROUP BY sucursales.nombre "
    "ORDER BY ventas_netas DESC LIMIT 1000"
)


def _raw() -> dict[str, Any]:
    yaml = importlib.import_module("yaml")
    data: dict[str, Any] = yaml.safe_load(EXAMPLE.read_text())
    return data


@pytest.fixture
def model() -> SemanticModel:
    return parse_semantic_model(copy.deepcopy(_raw()))


def test_dibuja_solo_las_columnas_usadas_y_para_que(model: SemanticModel) -> None:
    diagram = describe_sql(POR_SUCURSAL, "sqlite", model)

    assert diagram is not None
    ventas, sucursales = diagram.tables
    assert ventas.name == "ventas_mensuales"
    assert [c.name for c in ventas.columns] == ["mes", "sucursal_id", "total_ventas"]
    total = ventas.columns[2]
    assert total.uses == ["aggregate"] and total.aggregate == "SUM"
    assert total.alias == "ventas_netas" and total.type == "numeric(16,2)"
    assert ventas.other_columns == 2  # num_facturas y unidades quedan plegadas
    assert [c.name for c in sucursales.columns] == ["id", "nombre"]
    assert sucursales.columns[1].uses == ["select", "group"]
    assert sucursales.other_columns == 3


def test_el_join_une_las_columnas_exactas_con_la_condicion_completa(
    model: SemanticModel,
) -> None:
    diagram = describe_sql(POR_SUCURSAL, "sqlite", model)

    assert diagram is not None
    (join,) = diagram.joins
    assert (join.kind, join.left_ref, join.left_column) == (
        "INNER",
        "ventas_mensuales",
        "sucursal_id",
    )
    assert (join.right_ref, join.right_column) == ("sucursales", "id")
    assert join.condition == "sucursales.id = ventas_mensuales.sucursal_id"
    assert all(c.key for c in diagram.tables[0].columns if "join" in c.uses)


def test_filtros_agrupacion_orden_limite_y_resultado(model: SemanticModel) -> None:
    diagram = describe_sql(POR_SUCURSAL, "sqlite", model)

    assert diagram is not None
    assert diagram.filters == ["ventas_mensuales.mes >= '2026-01-01'"]
    assert diagram.group_by == ["sucursales.nombre"]
    assert diagram.order_by == ["ventas_netas DESC"]
    assert diagram.limit == 1000
    assert [(o.name, o.expression) for o in diagram.outputs] == [
        ("sucursales.nombre", "sucursales.nombre"),
        ("ventas_netas", "SUM(ventas_mensuales.total_ventas)"),
    ]


def test_alias_left_join_y_top_de_sql_server(model: SemanticModel) -> None:
    sql = (
        "SELECT TOP 5 p.nombre, COUNT(*) AS lineas FROM factura_detalle AS d "
        "LEFT JOIN productos AS p ON d.producto_id = p.id GROUP BY p.nombre ORDER BY lineas DESC"
    )

    diagram = describe_sql(sql, "tsql", model)

    assert diagram is not None
    assert [(t.name, t.alias) for t in diagram.tables] == [
        ("factura_detalle", "d"),
        ("productos", "p"),
    ]
    (join,) = diagram.joins
    assert join.kind == "LEFT"
    assert (join.left_ref, join.left_column) == ("d", "producto_id")
    assert (join.right_ref, join.right_column) == ("p", "id")
    assert diagram.limit == 5
    assert ("lineas", "COUNT(*)") in [(o.name, o.expression) for o in diagram.outputs]


def test_una_tabla_unida_dos_veces_son_dos_cajas(model: SemanticModel) -> None:
    sql = (
        "SELECT s.ciudad, su.nombre AS sucursal, SUM(f.total) AS total FROM facturas AS f "
        "JOIN sucursales AS s ON f.sucursal_id = s.id "
        "JOIN sucursales AS su ON f.sucursal_id = su.id GROUP BY s.ciudad, su.nombre"
    )

    diagram = describe_sql(sql, "sqlite", model)

    assert diagram is not None
    assert [(t.ref, t.name) for t in diagram.tables] == [
        ("f", "facturas"),
        ("s", "sucursales"),
        ("su", "sucursales"),
    ]
    assert [c.name for c in diagram.tables[1].columns] == ["id", "ciudad"]
    assert [c.name for c in diagram.tables[2].columns] == ["id", "nombre"]
    assert [(j.left_ref, j.right_ref) for j in diagram.joins] == [("f", "s"), ("f", "su")]


def test_columnas_ocultas_no_se_nombran_ni_se_cuentan() -> None:
    data = _raw()
    clientes = next(t for t in data["tables"] if t["name"] == "clientes")
    visibles = [c for c in clientes["columns"] if not c.get("hidden")]
    model = parse_semantic_model(data)

    diagram = describe_sql("SELECT ciudad FROM clientes", "sqlite", model)

    assert diagram is not None
    (tabla,) = diagram.tables
    assert [c.name for c in tabla.columns] == ["ciudad"]
    assert tabla.other_columns == len(visibles) - 1


def test_sql_ilegible_no_tiene_diagrama(model: SemanticModel) -> None:
    assert describe_sql("esto no es SQL ((", "sqlite", model) is None
    assert describe_sql("SELECT 1", "sqlite", model) is None  # sin tablas no hay nada que dibujar
