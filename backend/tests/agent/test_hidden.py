"""Qué preguntas nombran un dato oculto del modelo."""

from pathlib import Path

import pytest
import yaml

from app.agent.hidden import hidden_term
from app.semantic.schema import SemanticModel, parse_semantic_model

EXAMPLES = Path(__file__).parents[3] / "examples"


def _model(name: str) -> SemanticModel:
    path = EXAMPLES / name / "semantic-model.yaml"
    return parse_semantic_model(yaml.safe_load(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("example", "question", "term"),
    [
        ("ventas", "¿Cuál es la cédula del cliente 15?", "cédula"),
        ("ventas", "List the email address of every customer", "email"),
        ("omnicanal", "Lista la cédula o NIT de todos los clientes empresa", "cédula"),
        ("omnicanal", "Dame los correos electrónicos de los clientes", "correo"),
    ],
)
def test_reconoce_el_dato_oculto(example: str, question: str, term: str) -> None:
    assert hidden_term(question, _model(example)) == term


@pytest.mark.parametrize(
    ("example", "question"),
    [
        ("ventas", "¿Quiénes son los 10 clientes que más compraron?"),
        ("omnicanal", "Lista los proveedores y su NIT"),  # `proveedores.nit` es visible
    ],
)
def test_lo_visible_no_se_rechaza(example: str, question: str) -> None:
    assert hidden_term(question, _model(example)) is None
