"""Métrica ambigua por sinónimos compartidos, sin IA ni red."""

import importlib
from pathlib import Path

import pytest

from app.agent.ambiguity import ambiguous_metrics
from app.engine.catalog import Catalog
from app.semantic.schema import SemanticModel, parse_semantic_model

EXAMPLES = Path(__file__).parents[3] / "examples"


@pytest.fixture(scope="module", params=["ventas", "omnicanal"])
def model(request: pytest.FixtureRequest) -> SemanticModel:
    yaml = importlib.import_module("yaml")
    path = EXAMPLES / request.param / "semantic-model.yaml"
    return parse_semantic_model(yaml.safe_load(path.read_text()))


def _names(model: SemanticModel, question: str, previous: str | None = None) -> list[str]:
    chosen = Catalog(model).find_metric("ventas_netas")
    return [m.name for m in ambiguous_metrics(model.metrics, chosen, question, previous)]


@pytest.mark.parametrize(
    "question",
    ["¿Cuánto facturé el mes pasado?", "¿Cuánto FACTURAMOS ayer?", "Facturacion por canal"],
)
def test_un_sinonimo_compartido_es_ambiguo(model: SemanticModel, question: str) -> None:
    assert _names(model, question) == ["ventas_netas", "ventas_sin_iva"]


@pytest.mark.parametrize(
    "question",
    [
        "¿Cuánto vendí el mes pasado?",
        "Dime los ingresos de este trimestre",
        "¿Cuántas facturas emitimos este año?",
        "Facturación sin IVA este mes",  # «IVA» distingue a una de las dos
        "Facturación neta este mes",
    ],
)
def test_sin_palabra_compartida_o_con_una_que_distingue_no_pregunta(
    model: SemanticModel, question: str
) -> None:
    assert _names(model, question) == []


def test_no_pregunta_si_la_conversacion_ya_iba_de_esa_metrica(model: SemanticModel) -> None:
    question = "¿Y cuánto facturé este mes?"
    assert _names(model, question, previous="ventas_netas") == []
    assert _names(model, question, previous="num_facturas") != []
