"""Compras, envíos, posventa y gastos: datos coherentes y métricas que se pueden desglosar."""

import sqlite3
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
import yaml

from app.demo import catalog
from app.demo.omnicanal_seed import generar
from app.engine.builder import build_sql
from app.engine.catalog import Catalog
from app.semantic.schema import SemanticModel, parse_semantic_model

HASTA = date(2026, 11, 25)
METRICAS = [
    "envios_realizados",
    "entregas_a_tiempo",
    "costo_envios",
    "compras_proveedores",
    "garantias_reportadas",
    "casos_soporte_abiertos",
    "calificacion_promedio",
    "gastos_operativos",
]


@pytest.fixture(scope="module")
def conn(tmp_path_factory: pytest.TempPathFactory) -> Iterator[sqlite3.Connection]:
    ruta = tmp_path_factory.mktemp("operacion") / "omnicanal.db"
    generar(ruta, seed=42, hasta=HASTA)
    c = sqlite3.connect(ruta)
    yield c
    c.close()


@pytest.fixture(scope="module")
def modelo() -> SemanticModel:
    data = yaml.safe_load(catalog.model_file(catalog.DEMOS["omnicanal"]).read_text("utf-8"))
    for metric in data["metrics"]:
        metric["requires_period"] = False
    return parse_semantic_model(data)


@pytest.mark.parametrize(
    "condicion",
    [
        "envios e JOIN facturas f ON f.id = e.factura_id"
        " WHERE f.canal = 'TIENDA' OR f.estado != 'PAGADA' OR e.fecha_despacho < f.fecha",
        "envios WHERE fecha_entrega < fecha_despacho OR fecha_entrega > '2026-11-25'",
        "envios WHERE (estado = 'ENTREGADO') != (fecha_entrega IS NOT NULL)",
        "ordenes_compra o WHERE total !="
        " (SELECT SUM(total_linea) FROM orden_compra_detalle WHERE orden_compra_id = o.id)",
        "orden_compra_detalle d JOIN ordenes_compra o ON o.id = d.orden_compra_id"
        " JOIN productos p ON p.id = d.producto_id WHERE p.proveedor_id != o.proveedor_id",
        "ordenes_compra WHERE (estado = 'RECIBIDA') != (fecha_recibo IS NOT NULL)",
        "casos_soporte WHERE (estado = 'CERRADO') != (fecha_cierre IS NOT NULL)",
        "garantias WHERE estado != 'APROBADA' AND costo > 0",
        "encuestas_satisfaccion WHERE calificacion NOT BETWEEN 1 AND 5"
        " OR recomienda NOT BETWEEN 0 AND 10",
    ],
)
def test_no_hay_filas_incoherentes(conn: sqlite3.Connection, condicion: str) -> None:
    assert conn.execute(f"SELECT COUNT(*) FROM {condicion}").fetchone()[0] == 0


@pytest.mark.parametrize("tabla", ["envios", "casos_soporte", "encuestas_satisfaccion"])
def test_la_sucursal_copiada_es_la_de_la_factura(conn: sqlite3.Connection, tabla: str) -> None:
    sql = (
        f"SELECT COUNT(*) FROM {tabla} t JOIN facturas f ON f.id = t.factura_id "
        "WHERE t.sucursal_id != f.sucursal_id"
    )
    assert conn.execute(sql).fetchone()[0] == 0


def test_llegar_tarde_baja_la_calificacion(conn: sqlite3.Connection) -> None:
    a_tiempo, tarde = (
        conn.execute(
            "SELECT AVG(q.calificacion) FROM encuestas_satisfaccion q "
            f"JOIN envios e ON e.factura_id = q.factura_id WHERE e.fecha_entrega {signo} "
            "e.fecha_prometida"
        ).fetchone()[0]
        for signo in ("<=", ">")
    )
    assert tarde < a_tiempo - 1


def test_las_empresas_compran_por_los_tres_canales(conn: sqlite3.Connection) -> None:
    canales = conn.execute(
        "SELECT DISTINCT f.canal FROM facturas f JOIN clientes c ON c.id = f.cliente_id "
        "WHERE c.segmento = 'EMPRESA'"
    ).fetchall()
    assert {c[0] for c in canales} == {"TIENDA", "ONLINE", "MAYORISTA"}


@pytest.mark.parametrize("nombre", METRICAS)
def test_cada_desglose_suma_el_total(
    conn: sqlite3.Connection, modelo: SemanticModel, nombre: str
) -> None:
    metrica = next(m for m in modelo.metrics if m.name == nombre)
    catalogo = Catalog(modelo)
    total = conn.execute(build_sql(modelo, catalogo.verify(nombre, []), "sqlite").sql).fetchone()[0]
    assert total > 0
    for dimension in metrica.dimensions:
        sql = build_sql(modelo, catalogo.verify(nombre, [dimension]), "sqlite").sql
        filas = conn.execute(sql).fetchall()
        assert filas, dimension
        if metrica.additive:
            assert sum(f[-1] for f in filas) == total, dimension


def test_una_base_de_otra_version_se_vuelve_a_generar(tmp_path: Path) -> None:
    spec = catalog.DEMOS["omnicanal"]
    vieja = tmp_path / spec.db_file
    with sqlite3.connect(vieja) as c:
        c.execute("CREATE TABLE facturas (id INTEGER)")

    catalog.ensure_db(spec, tmp_path)

    with sqlite3.connect(vieja) as c:
        assert c.execute("SELECT COUNT(*) FROM envios").fetchone()[0] > 0
    antes = vieja.stat().st_mtime_ns
    catalog.ensure_db(spec, tmp_path)
    assert vieja.stat().st_mtime_ns == antes  # la vigente se reutiliza
