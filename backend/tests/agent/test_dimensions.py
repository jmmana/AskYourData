"""Qué dimensiones del plan se descartan por no estar en la pregunta."""

from pathlib import Path

import pytest
import yaml

from app.agent.dimensions import unrequested_dimensions
from app.engine.catalog import Catalog
from app.semantic.schema import parse_semantic_model

MODEL_FILE = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
CANAL = "facturas.canal"
SUCURSAL = "sucursales.nombre"
MARCA = "productos.marca"


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return Catalog(parse_semantic_model(yaml.safe_load(MODEL_FILE.read_text(encoding="utf-8"))))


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
