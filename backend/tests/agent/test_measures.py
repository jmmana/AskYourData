"""Preguntas por una cifra que ninguna métrica mide."""

import importlib
from pathlib import Path

import pytest

from app.agent.measures import unmeasured_column
from app.semantic.schema import SemanticModel, parse_semantic_model

ROOT = Path(__file__).parents[3]


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    path = ROOT / "examples" / "omnicanal" / "semantic-model.yaml"
    return parse_semantic_model(yaml.safe_load(path.read_text()))


def _find(model: SemanticModel, question: str, name: str, role: str | None = None) -> object:
    metric = next(m for m in model.metrics if m.name == name)
    return unmeasured_column(question, metric, model, role)


@pytest.mark.parametrize(
    ("question", "term"),
    [
        ("Existencias actuales por región de la bodega", "existencias"),
        ("¿Cuánto stock hay en cada bodega?", "stock"),
    ],
)
def test_las_existencias_no_son_las_salidas(model: SemanticModel, question: str, term: str) -> None:
    found = _find(model, question, "salidas_inventario")
    assert found == (term, "inventario.existencias")


@pytest.mark.parametrize(
    ("question", "metric"),
    [
        ("Salidas de inventario del mes pasado por categoría principal", "salidas_inventario"),
        ("¿Cuánto vendí este mes?", "ventas_netas"),
        ("¿Cuál fue el costo de los envíos en 2025?", "costo_envios"),
        ("Rotación de las existencias este año", "salidas_inventario"),  # nombra la métrica
    ],
)
def test_una_pregunta_por_la_metrica_pasa(model: SemanticModel, question: str, metric: str) -> None:
    assert _find(model, question, metric) is None


def test_en_el_set_solo_se_desvian_las_preguntas_por_existencias(model: SemanticModel) -> None:
    yaml = importlib.import_module("yaml")
    folder = ROOT / "evals" / "omnicanal" / "casos"
    cases = [case for path in folder.glob("*.yaml") for case in yaml.safe_load(path.read_text())]
    questions = [case["question"] for case in cases if "question" in case]
    assert len(questions) > 60
    found = {
        q
        for q in questions
        for metric in model.metrics
        if unmeasured_column(q, metric, model, None) is not None
    }
    assert found == {
        "Existencias actuales por región de la bodega y categoría principal",
        "Existencias por categoría principal",
    }
