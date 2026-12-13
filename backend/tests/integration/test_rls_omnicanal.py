"""El rol gerente_sucursal de la demo omnicanal no ve líneas, pagos ni devoluciones ajenas (#287).

Corre solo con SQLite y el guardián real (sqlguardllm): no necesita servidores.
"""

import importlib
import sqlite3
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.db.models import Datasource
from app.demo.omnicanal_seed import generar
from app.engine.guard import GuardCache, check_sql
from app.engine.rls import build_user_context
from app.semantic.schema import SemanticModel, parse_semantic_model

EJEMPLO = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
ROL = "gerente_sucursal"
SUCURSALES = [1, 2]
CONTEXTO = build_user_context({"sucursales": SUCURSALES})


@pytest.fixture(scope="module")
def modelo() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    data: dict[str, Any] = yaml.safe_load(EJEMPLO.read_text(encoding="utf-8"))
    return parse_semantic_model(data)


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> sqlite3.Connection:
    ruta = tmp_path_factory.mktemp("omni_rls") / "omnicanal.db"
    generar(ruta, seed=42, hasta=date(2026, 12, 1), facturas=3_000)
    return sqlite3.connect(ruta)


def _ejecutar(sql: str, modelo: SemanticModel, db: sqlite3.Connection, rol: str = ROL) -> list[Any]:
    fuente = Datasource(id=uuid.uuid4(), name="omni", dialect="sqlite", max_rows=100_000)
    resultado = check_sql(sql, modelo, fuente, 1, rol, GuardCache(), CONTEXTO)
    assert resultado.allowed, resultado.violations
    assert resultado.sql is not None
    return db.execute(resultado.sql).fetchall()


def _sucursales_de_facturas(db: sqlite3.Connection, ids: set[int], tabla: str) -> set[int]:
    puente = {
        "factura_detalle": "SELECT factura_id FROM factura_detalle WHERE id IN",
        "pagos": "SELECT factura_id FROM pagos WHERE id IN",
    }[tabla]
    marcas = ",".join(str(i) for i in ids) or "NULL"
    filas = db.execute(
        f"SELECT DISTINCT sucursal_id FROM facturas WHERE id IN ({puente} ({marcas}))"
    ).fetchall()
    return {f[0] for f in filas}


@pytest.mark.parametrize("tabla", ["factura_detalle", "pagos"])
def test_solo_ve_lineas_y_pagos_de_sus_sucursales(
    modelo: SemanticModel, db: sqlite3.Connection, tabla: str
) -> None:
    visibles = {f[0] for f in _ejecutar(f"SELECT id FROM {tabla}", modelo, db)}
    todos = {f[0] for f in db.execute(f"SELECT id FROM {tabla}")}
    assert visibles and visibles < todos
    assert _sucursales_de_facturas(db, visibles, tabla) <= set(SUCURSALES)


@pytest.mark.parametrize("tabla", ["factura_detalle", "pagos"])
def test_consulta_directa_a_otra_sucursal_no_devuelve_filas(
    modelo: SemanticModel, db: sqlite3.Connection, tabla: str
) -> None:
    sql = (
        f"SELECT t.id FROM {tabla} AS t WHERE t.factura_id IN "
        "(SELECT id FROM facturas WHERE sucursal_id NOT IN (1, 2))"
    )
    assert _ejecutar(sql, modelo, db) == []
    # Control: sin rol restringido sí existen esas filas.
    assert _ejecutar(sql, modelo, db, "gerencia_general")


def test_devoluciones_tambien_quedan_filtradas(
    modelo: SemanticModel, db: sqlite3.Connection
) -> None:
    visibles = {f[0] for f in _ejecutar("SELECT id FROM devoluciones", modelo, db)}
    permitidas = {
        f[0]
        for f in db.execute(
            "SELECT dv.id FROM devoluciones dv JOIN factura_detalle d "
            "ON d.id = dv.factura_detalle_id JOIN facturas f ON f.id = d.factura_id "
            "WHERE f.sucursal_id IN (1, 2)"
        )
    }
    assert visibles == permitidas


def test_los_joins_desde_facturas_siguen_funcionando(
    modelo: SemanticModel, db: sqlite3.Connection
) -> None:
    filas = _ejecutar(
        "SELECT f.sucursal_id, SUM(d.total_linea) AS lineas, SUM(p.valor) AS pagos "
        "FROM facturas AS f JOIN factura_detalle AS d ON d.factura_id = f.id "
        "JOIN pagos AS p ON p.factura_id = f.id GROUP BY f.sucursal_id ORDER BY 1",
        modelo,
        db,
    )
    assert filas
    assert {int(f[0]) for f in filas} <= set(SUCURSALES)
