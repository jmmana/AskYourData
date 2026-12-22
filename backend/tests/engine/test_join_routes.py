"""Rutas de unión empatadas: `facturas` llega a `ciudades` por el cliente y por la sucursal."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from app.engine.builder import AmbiguousJoinPathError, build_sql
from app.engine.catalog import AmbiguousFilterPathError, Catalog, PlanFilter, VerifiedPlan
from app.engine.summary import route_summary
from app.semantic.context import build_context
from app.semantic.schema import SemanticModel, SemanticModelError, parse_semantic_model

MODEL_FILE = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
MEDELLIN = PlanFilter("ciudades.nombre", "=", "Medellín")
POR_SUCURSAL = "LEFT JOIN ciudades ON sucursales.ciudad_id = ciudades.id"
POR_CLIENTE = "LEFT JOIN ciudades ON clientes.ciudad_id = ciudades.id"


def _data(joins: list[str] | None, dimensions: list[str] | None = None) -> dict[str, Any]:
    """El modelo omnicanal con una sola métrica, sin período para simplificar el SQL."""
    data: dict[str, Any] = yaml.safe_load(MODEL_FILE.read_text(encoding="utf-8"))
    metric = next(m for m in data["metrics"] if m["name"] == "ventas_netas")
    metric["requires_period"] = False
    metric.pop("joins", None)
    if joins is not None:
        metric["joins"] = joins
    metric["dimensions"] = dimensions or ["sucursales.nombre"]
    data["metrics"] = [metric]
    return data


def _errors(data: dict[str, Any]) -> str:
    with pytest.raises(SemanticModelError) as info:
        parse_semantic_model(data)
    return str(info.value)


def test_filtro_con_rutas_empatadas_se_rechaza() -> None:
    model = parse_semantic_model(_data(None))

    with pytest.raises(AmbiguousFilterPathError) as info:
        Catalog(model).verify("ventas_netas", filters=[MEDELLIN])

    assert set(info.value.joins) == {"clientes.ciudad_id", "sucursales.ciudad_id"}


def test_el_empate_se_detecta_aunque_este_antes_del_destino() -> None:
    model = parse_semantic_model(_data(None))
    region = PlanFilter("regiones.nombre", "=", "Caribe")

    with pytest.raises(AmbiguousFilterPathError):
        Catalog(model).verify("ventas_netas", filters=[region])


def test_el_constructor_tampoco_elige() -> None:
    model = parse_semantic_model(_data(None))
    plan = VerifiedPlan(model.metrics[0], (), (MEDELLIN,))

    with pytest.raises(AmbiguousJoinPathError):
        build_sql(model, plan, "sqlite")


@pytest.mark.parametrize(
    ("join", "esperado", "descartado"),
    [
        ("sucursales.ciudad_id", POR_SUCURSAL, POR_CLIENTE),
        ("clientes.ciudad_id", POR_CLIENTE, POR_SUCURSAL),
    ],
)
def test_joins_decide_la_ruta(join: str, esperado: str, descartado: str) -> None:
    model = parse_semantic_model(_data([join], ["regiones.nombre"]))
    plan = Catalog(model).verify("ventas_netas", ["regiones.nombre"], [MEDELLIN])

    sql = build_sql(model, plan, "sqlite").sql

    assert esperado in sql
    assert descartado not in sql


def test_dimension_con_empate_no_valida_sin_joins() -> None:
    assert "`joins`" in _errors(_data(None, ["regiones.nombre"]))


@pytest.mark.parametrize(
    ("joins", "mensaje"),
    [
        (["sucursales.no_existe"], "no es el origen"),
        (["bodegas.ciudad_id"], "No se llega a"),
        (["sucursales.ciudad_id", "clientes.ciudad_id"], "Ya hay otra ruta"),
    ],
)
def test_joins_invalidos(joins: list[str], mensaje: str) -> None:
    assert mensaje in _errors(_data(joins))


def _con_resumida(joins: list[str]) -> SemanticModel:
    data = _data(joins, ["ciudades.nombre"])
    data["tables"].append(
        {
            "name": "ventas_dia",
            "columns": [
                {"name": "dia", "type": "date", "role": "time"},
                {"name": "sucursal_id", "type": "integer", "role": "id"},
                {"name": "total", "type": "integer", "role": "measure"},
            ],
        }
    )
    data["relationships"].append({"from": "ventas_dia.sucursal_id", "to": "sucursales.id"})
    data["summary_tables"] = [
        {
            "table": "ventas_dia",
            "grain": "day",
            "time_column": "dia",
            "metrics": {"ventas_netas": "SUM(total)"},
        }
    ]
    return parse_semantic_model(data)


@pytest.mark.parametrize(
    ("join", "tabla"), [("sucursales.ciudad_id", "ventas_dia"), ("clientes.ciudad_id", None)]
)
def test_una_resumida_no_cambia_la_ruta(join: str, tabla: str | None) -> None:
    # La resumida solo conoce la sucursal: no sirve si la métrica usa la ciudad del cliente.
    model = _con_resumida([join])
    plan = Catalog(model).verify("ventas_netas", ["ciudades.nombre"])

    assert route_summary(model, plan).table == tabla


def test_el_contexto_de_la_ia_dice_la_ruta() -> None:
    model = parse_semantic_model(_data(["sucursales.ciudad_id"], ["ciudades.nombre"]))

    assert "(se une por: sucursales.ciudad_id)" in build_context(model)


def test_la_demo_usa_la_ciudad_de_la_sucursal() -> None:
    model = parse_semantic_model(yaml.safe_load(MODEL_FILE.read_text(encoding="utf-8")))
    catalog = Catalog(model)

    for metric in model.metrics:
        plan = catalog.verify(metric.name, ["ciudades.nombre", "regiones.nombre"], [MEDELLIN])
        assert plan.dimensions == ("ciudades.nombre", "regiones.nombre")
