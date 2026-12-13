"""Pruebas de ataque permanentes contra nuestra política (sqlguardllm 1.x, issue #236).

Cada caso pasa por `check_sql` con el modelo de ejemplo y comprueba lo que garantiza
`docs/SEGURIDAD.md`: una sola sentencia de solo lectura, tablas y columnas permitidas, filtros por
rol, límite de filas y falla cerrada.
"""

import importlib
import re
import uuid
from pathlib import Path
from typing import Any

import pytest

from app.db.models import Datasource
from app.engine.guard import GuardCache, GuardResult, check_sql
from app.engine.rls import build_user_context
from app.semantic.schema import SemanticModel, parse_semantic_model

EXAMPLE = Path(__file__).parents[3] / "examples" / "ventas" / "semantic-model.yaml"
FILTERED_ROLE = "gerente_sucursal"
FULL_ROLE = "gerencia_general"
CONTEXT = build_user_context({"sucursales": [1, 2]})


def _model() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    data: dict[str, Any] = yaml.safe_load(EXAMPLE.read_text())
    return parse_semantic_model(data)


def _check(
    sql: str,
    dialect: str = "postgres",
    role: str = FULL_ROLE,
    context: Any = None,
) -> GuardResult:
    source = Datasource(id=uuid.uuid4(), name="demo", dialect=dialect, max_rows=500)
    return check_sql(sql, _model(), source, 1, role, GuardCache(), context)


def _codes(result: GuardResult) -> set[str]:
    return {v.code for v in result.violations}


def _rejected(result: GuardResult) -> None:
    assert not result.allowed
    assert result.sql is None
    assert result.violations
    assert all(v.message for v in result.violations)


def test_escritura_escondida_en_un_cte() -> None:
    result = _check("WITH d AS (DELETE FROM facturas RETURNING *) SELECT * FROM d")
    _rejected(result)
    assert "write_operation" in _codes(result)


def test_select_into() -> None:
    result = _check("SELECT total INTO copia FROM facturas", "tsql")
    _rejected(result)
    assert "write_operation" in _codes(result)


def test_columna_oculta() -> None:
    result = _check("SELECT email FROM clientes")
    _rejected(result)
    assert "hidden_column" in _codes(result)


def test_select_estrella_sobre_tabla_con_columnas_ocultas() -> None:
    result = _check("SELECT * FROM clientes")
    _rejected(result)
    assert "hidden_column" in _codes(result)


def test_filtro_de_rol_no_se_evade_con_or_1_igual_1() -> None:
    sql = "SELECT total FROM facturas WHERE sucursal_id = 999 OR 1 = 1"
    result = _check(sql, role=FILTERED_ROLE, context=CONTEXT)
    assert result.allowed
    assert result.sql is not None
    text = re.sub(r"\s+", " ", result.sql)
    # El filtro del rol envuelve la tabla: el OR del usuario solo actúa dentro de él.
    assert re.search(r"FROM \(SELECT \* FROM facturas WHERE sucursal_id IN \(1, 2\)\)", text)
    assert text.index("sucursal_id IN (1, 2)") < text.index("999")


def test_sin_contexto_de_usuario_falla_cerrado() -> None:
    result = _check("SELECT total FROM facturas", role=FILTERED_ROLE, context=None)
    _rejected(result)
    assert "missing_context" in _codes(result)
    assert result.user_config_problem


def test_multiples_sentencias() -> None:
    result = _check("SELECT 1; DROP TABLE facturas")
    _rejected(result)
    assert "multiple_statements" in _codes(result)


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("postgres", "SELECT pg_sleep(10)"),
        ("tsql", "SELECT * FROM OPENROWSET('SQLNCLI', 'x', 'SELECT 1')"),
        ("mysql", "SELECT SLEEP(10)"),
        ("oracle", "SELECT UTL_HTTP.REQUEST('http://x') FROM dual"),
    ],
)
def test_funcion_prohibida_por_dialecto(dialect: str, sql: str) -> None:
    result = _check(sql, dialect)
    _rejected(result)


def test_literal_con_punto_y_coma_y_drop_se_permite() -> None:
    result = _check("SELECT total FROM facturas WHERE canal = 'x; DROP TABLE facturas'")
    assert result.allowed
    assert result.violations == ()
    assert result.sql is not None
    assert "DROP TABLE" in result.sql
    assert "LIMIT 500" in result.sql.upper()
