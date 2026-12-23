"""Un filtro del plan no puede contradecir lo que la métrica ya fija."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from app.agent.metric_filters import contradiction
from app.engine.catalog import Catalog, PlanFilter
from app.semantic.schema import Metric, parse_semantic_model

FILE = Path(__file__).parents[3] / "examples" / "ventas" / "semantic-model.yaml"


@pytest.fixture(scope="module")
def metric() -> Metric:
    model = parse_semantic_model(yaml.safe_load(FILE.read_text(encoding="utf-8")))
    return Catalog(model).find_metric("ventas_netas")


@pytest.mark.parametrize(
    ("field", "op", "value", "clashes"),
    [
        ("facturas.estado", "=", "PENDIENTE", True),
        ("facturas.estado", "in", ["PAGADA", "PENDIENTE"], True),
        ("facturas.estado", "=", "pagada", False),
        ("facturas.canal", "=", "ONLINE", False),
    ],
)
def test_solo_choca_otro_valor_de_la_misma_columna(
    metric: Metric, field: str, op: str, value: Any, clashes: bool
) -> None:
    assert (contradiction(metric, [PlanFilter(field, op, value)]) is not None) == clashes
