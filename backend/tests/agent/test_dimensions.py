"""Qué dimensiones del plan se descartan por no estar en la pregunta."""

from pathlib import Path

import pytest
import yaml

from app.agent.dimensions import (
    level_as_filter,
    missing_breakdown,
    ranked_grain,
    unknown_breakdown,
    unrequested_dimensions,
)
from app.engine.catalog import Catalog, PlanFilter
from app.semantic.schema import SemanticModel, parse_semantic_model

MODEL_FILE = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
CANAL = "facturas.canal"
SUCURSAL = "sucursales.nombre"
MARCA = "productos.marca"


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    return parse_semantic_model(yaml.safe_load(MODEL_FILE.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def catalog(model: SemanticModel) -> Catalog:
    return Catalog(model)


@pytest.mark.parametrize(
    "question",
    [
        "¿Cuánto vendí este mes?",
        "How much did we sell last month?",
        "Ventas netas por mes",
        "Sales by month this year",
        "¿Cuánto vendimos el mes pasado, por favor?",
        "¿Por qué bajaron las ventas?",
        "Total de ventas por año",
    ],
)
def test_una_pregunta_de_total_o_de_serie_no_lleva_dimensiones(
    catalog: Catalog, question: str
) -> None:
    dims = [SUCURSAL, CANAL]
    assert unrequested_dimensions(catalog, "ventas_netas", dims, question) == dims


def test_descarta_solo_la_que_no_se_pide(catalog: Catalog) -> None:
    dims = [SUCURSAL, CANAL]
    assert unrequested_dimensions(catalog, "ventas_netas", dims, "Ventas por sucursal") == [CANAL]


@pytest.mark.parametrize(
    ("metric", "dimension", "question"),
    [
        ("ventas_netas", CANAL, "Net sales by channel last month"),
        ("ventas_netas", CANAL, "Sales per channel"),
        ("ventas_netas", CANAL, "Show sales for each channel"),
        ("unidades_vendidas", MARCA, "Top 3 brands by units sold last quarter"),
        ("ventas_netas", SUCURSAL, "Ventas por punto físico"),
        ("recaudo", "medios_pago.nombre", "Recaudo por medio de pago"),
    ],
)
def test_un_desglose_con_una_palabra_desconocida_no_se_descarta(
    catalog: Catalog, metric: str, dimension: str, question: str
) -> None:
    assert unrequested_dimensions(catalog, metric, [dimension], question) == []


def test_un_valor_filtrado_no_es_un_desglose(catalog: Catalog) -> None:
    question = "¿Cuánto fue lo vendido por Ana López?"

    assert unrequested_dimensions(
        catalog, "ventas_netas", [SUCURSAL], question, filter_values=["Ana López"]
    ) == [SUCURSAL]


def test_un_nivel_de_la_jerarquia_tras_por_es_un_desglose(model: SemanticModel) -> None:
    item = PlanFilter("empleados.cargo", "=", "Gerente regional")

    found = level_as_filter(model, [item], "Ventas del año pasado por gerente regional")

    assert found == (item, "empleados.jefe_id")


@pytest.mark.parametrize(
    ("field", "value", "question"),
    [
        (
            "empleados.cargo",
            "Gerente regional",
            "¿Cuántos empleados tienen cargo gerente regional?",
        ),
        ("empleados.nombre", "Ana López", "Lo vendido por Ana López"),
        ("facturas.canal", "whatsapp", "Ventas por WhatsApp este mes"),
    ],
)
def test_un_filtro_de_verdad_no_es_un_desglose(
    model: SemanticModel, field: str, value: str, question: str
) -> None:
    assert level_as_filter(model, [PlanFilter(field, "=", value)], question) is None


def test_ventas_por_color_nombra_la_metrica_que_si_existe(catalog: Catalog) -> None:
    found = unknown_breakdown(catalog, catalog.metrics, "Ventas por color el mes pasado")

    assert found is not None and found.name == "ventas_netas"


@pytest.mark.parametrize(
    "question", ["Ventas por canal", "Escríbeme un poema por favor", "¿Cuánto gana Ana por hora?"]
)
def test_sin_un_desglose_desconocido_no_hay_nada_que_ofrecer(
    catalog: Catalog, question: str
) -> None:
    assert unknown_breakdown(catalog, catalog.metrics, question) is None


@pytest.mark.parametrize(
    ("question", "grain"),
    [
        ("¿Qué día de 2025 se vendió más?", "day"),
        ("¿Cuál fue el mejor mes del año?", "month"),
        ("Which quarter had the highest sales?", "quarter"),
        ("¿Cuánto vendí el año pasado?", None),
        ("¿Por qué día a día vendemos menos?", None),
    ],
)
def test_reconoce_la_unidad_de_tiempo_que_se_compara(question: str, grain: str | None) -> None:
    assert ranked_grain(question) == grain


@pytest.mark.parametrize(
    ("metric", "question", "expected"),
    [
        ("unidades_devueltas", "Unidades devueltas por motivo y proveedor", "proveedores.nombre"),
        ("unidades_devueltas", "Unidades devueltas por motivo en 2025", None),
        ("unidades_devueltas", "Unidades devueltas por motivo y marca", None),
        ("unidades_devueltas", "Devoluciones a proveedores por motivo", None),
        ("ventas_netas", "Ventas netas por tienda y canal", None),
    ],
)
def test_encuentra_el_desglose_que_la_metrica_no_admite(
    model: SemanticModel, catalog: Catalog, metric: str, question: str, expected: str | None
) -> None:
    assert missing_breakdown(model, catalog.find_metric(metric), question) == expected
