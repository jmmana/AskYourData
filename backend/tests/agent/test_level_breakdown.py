# ruff: noqa: F811
"""«Ventas por gerente regional»: el desglose es un nivel de la jerarquía, no una columna."""

import importlib
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.agent.events import Event
from app.db.models import Conversation
from app.engine.executor import QueryExecutor
from app.semantic.schema import parse_semantic_model
from tests.agent.test_orchestrator import (  # noqa: F401 (fixtures)
    EXAMPLE,
    METRIC_PLAN,
    _conversation,
    _datasource,
    _gateway,
    _of,
    _orchestrator,
    _turn,
    _types,
    query_executor,
    session,
)

# Las dos formas en que la IA lo escribe mal: un filtro por ese cargo o un desglose sin columna.
AS_FILTER = {"filters": [{"field": "empleados.cargo", "op": "=", "value": "Gerente regional"}]}
AS_DIMENSION = {"dimensions": ["gerente regional"]}


def _regional_managers(
    session: Session,
    tmp_path: Path,
    query_executor: QueryExecutor,
    retry: dict[str, Any],
    **plan: Any,
) -> tuple[list[Event], Conversation]:
    yaml = importlib.import_module("yaml")
    path = EXAMPLE.parents[1] / "omnicanal" / "semantic-model.yaml"
    omni = parse_semantic_model(yaml.safe_load(path.read_text()))
    datasource = _datasource(session, execute=False)
    conversation = _conversation(session, datasource)
    first = {**METRIC_PLAN, "period_text": "el año pasado", **plan}
    gateway = _gateway(first, retry, "Listo.")
    url = f"sqlite:///{tmp_path / 'vacia.db'}"
    role = omni.security.default_role
    assert role is not None
    orchestrator = _orchestrator(session, omni, datasource, gateway, url, query_executor, role=role)
    return _turn(orchestrator, conversation, "Ventas del año pasado por gerente regional"), (
        conversation
    )


@pytest.mark.parametrize("plan", [AS_FILTER, AS_DIMENSION])
def test_por_un_nivel_de_la_jerarquia_se_responde_con_sql(
    session: Session, tmp_path: Path, query_executor: QueryExecutor, plan: dict[str, Any]
) -> None:
    retry = {
        "intent": "sql",
        "sql": "SELECT g.nombre, SUM(f.total) AS ventas FROM facturas f "
        "JOIN empleados a ON a.id = f.empleado_id JOIN empleados s ON s.id = a.jefe_id "
        "JOIN empleados g ON g.id = s.jefe_id "
        "WHERE f.fecha >= '2025-01-01' AND f.fecha < '2026-01-01' GROUP BY g.nombre",
    }

    events, _ = _regional_managers(session, tmp_path, query_executor, retry, **plan)

    assert "error" not in _types(events)
    assert _of(events, "sql")[0]["origin"] == "llm"


@pytest.mark.parametrize("plan", [AS_FILTER, AS_DIMENSION])
def test_por_un_nivel_sin_sql_pregunta_y_suelta_el_filtro(
    session: Session, tmp_path: Path, query_executor: QueryExecutor, plan: dict[str, Any]
) -> None:
    retry = {"intent": "out_of_scope", "answer": "No puedo."}

    events, conversation = _regional_managers(session, tmp_path, query_executor, retry, **plan)

    assert _of(events, "clarification")[0]["slot"] == "dimension"
    assert conversation.last_plan is not None and conversation.last_plan["filters"] == []
    assert conversation.last_plan["dimensions"] == []


def test_otra_palabra_que_no_existe_sigue_preguntando(
    session: Session, tmp_path: Path, query_executor: QueryExecutor
) -> None:
    retry = {"intent": "sql", "sql": "SELECT 1"}

    events, _ = _regional_managers(session, tmp_path, query_executor, retry, dimensions=["color"])

    assert "«color»" in _of(events, "clarification")[0]["question"]
