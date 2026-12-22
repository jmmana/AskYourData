"""La vista `catalogo` da los niveles del catálogo sin perder ni duplicar ventas."""

import sqlite3
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
import yaml

from app.demo.omnicanal_seed import generar
from app.engine.builder import build_sql
from app.engine.catalog import Catalog
from app.semantic.schema import parse_semantic_model

MODEL_FILE = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"


@pytest.fixture(scope="module")
def conn(tmp_path_factory: pytest.TempPathFactory) -> Iterator[sqlite3.Connection]:
    ruta = tmp_path_factory.mktemp("catalogo") / "omnicanal.db"
    generar(ruta, seed=42, hasta=date(2026, 11, 25), facturas=3_000)
    c = sqlite3.connect(ruta)
    yield c
    c.close()


def test_hay_una_fila_por_linea_y_cubre_todos_los_productos(conn: sqlite3.Connection) -> None:
    total, distintas = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT categoria_id) FROM catalogo"
    ).fetchone()
    huerfanos = conn.execute(
        "SELECT COUNT(*) FROM productos WHERE categoria_id NOT IN "
        "(SELECT categoria_id FROM catalogo)"
    ).fetchone()[0]

    assert total == distintas > 0
    assert huerfanos == 0


def test_ventas_por_categoria_principal_coinciden_con_subir_por_padre_id(
    conn: sqlite3.Connection,
) -> None:
    data = yaml.safe_load(MODEL_FILE.read_text(encoding="utf-8"))
    for metric in data["metrics"]:
        metric["requires_period"] = False
    model = parse_semantic_model(data)
    plan = Catalog(model).verify("valor_vendido", ["catalogo.categoria_principal"])

    obtenido = dict(conn.execute(build_sql(model, plan, "sqlite").sql).fetchall())

    esperado = dict(
        conn.execute(
            "WITH RECURSIVE arriba(hoja, id) AS (SELECT id, id FROM categorias UNION ALL "
            "SELECT a.hoja, c.padre_id FROM arriba a JOIN categorias c ON c.id = a.id "
            "WHERE c.padre_id IS NOT NULL) "
            "SELECT c.nombre, SUM(d.total_linea) FROM factura_detalle d "
            "JOIN facturas f ON f.id = d.factura_id JOIN productos p ON p.id = d.producto_id "
            "JOIN arriba a ON a.hoja = p.categoria_id "
            "JOIN categorias c ON c.id = a.id AND c.nivel = 1 "
            "WHERE f.estado = 'PAGADA' GROUP BY c.nombre"
        ).fetchall()
    )
    assert obtenido == esperado
    assert len(obtenido) > 1
