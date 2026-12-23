import sqlite3
import time
from datetime import date
from pathlib import Path

import pytest

from app.demo.omnicanal_esquema import TABLAS
from app.demo.omnicanal_seed import generar
from app.demo.seed import main

HASTA = date(2026, 12, 1)


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> sqlite3.Connection:
    ruta = tmp_path_factory.mktemp("omni") / "omnicanal.db"
    generar(ruta, seed=7, hasta=HASTA, facturas=4_000)
    return sqlite3.connect(ruta)


def _uno(db: sqlite3.Connection, sql: str) -> int:
    fila = db.execute(sql).fetchone()
    return int(fila[0])


def test_llena_las_26_tablas(db: sqlite3.Connection) -> None:
    assert len(TABLAS) == 26
    for tabla in TABLAS:
        assert _uno(db, f"SELECT COUNT(*) FROM {tabla}") > 0, tabla


def test_reproducible_bit_a_bit(tmp_path: Path) -> None:
    a, b, c = (tmp_path / n for n in ("a.db", "b.db", "c.db"))
    generar(a, seed=3, hasta=HASTA, facturas=1_000)
    generar(b, seed=3, hasta=HASTA, facturas=1_000)
    generar(c, seed=4, hasta=HASTA, facturas=1_000)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()


def test_hasta_cambia_la_ventana(tmp_path: Path) -> None:
    ruta = tmp_path / "x.db"
    generar(ruta, seed=3, hasta=date(2025, 6, 30), facturas=1_000)
    conn = sqlite3.connect(ruta)
    assert conn.execute("SELECT MAX(fecha) FROM facturas").fetchone()[0] <= "2025-06-30"
    conn.close()


def test_integridad_referencial(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA foreign_keys = ON")
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_jerarquias_de_mas_de_tres_niveles(db: sqlite3.Connection) -> None:
    assert _uno(db, "SELECT MAX(nivel) FROM categorias") == 4
    malos = _uno(
        db,
        "SELECT COUNT(*) FROM categorias c JOIN categorias p ON p.id = c.padre_id "
        "WHERE c.nivel != p.nivel + 1",
    )
    assert malos == 0
    # Organización: jefe de jefe de jefe (4 niveles).
    cadena = _uno(
        db,
        "SELECT COUNT(*) FROM empleados e JOIN empleados j ON j.id = e.jefe_id "
        "JOIN empleados d ON d.id = j.jefe_id JOIN empleados r ON r.id = d.jefe_id",
    )
    assert cadena > 0
    # Venta de 7 saltos: región, ciudad, sucursal, factura, detalle, producto, categoría.
    saltos = _uno(
        db,
        "SELECT COUNT(*) FROM regiones r JOIN ciudades c ON c.region_id = r.id "
        "JOIN sucursales s ON s.ciudad_id = c.id JOIN facturas f ON f.sucursal_id = s.id "
        "JOIN factura_detalle d ON d.factura_id = f.id JOIN productos p ON p.id = d.producto_id "
        "JOIN categorias k ON k.id = p.categoria_id",
    )
    assert saltos == _uno(db, "SELECT COUNT(*) FROM factura_detalle")


def test_montos_enteros_y_coherentes(db: sqlite3.Connection) -> None:
    sql = "SELECT COUNT(*) FROM facturas WHERE total != subtotal - descuento + impuesto"
    assert _uno(db, sql) == 0
    sql = (
        "SELECT COUNT(*) FROM facturas f WHERE subtotal != "
        "(SELECT SUM(total_linea) FROM factura_detalle WHERE factura_id = f.id)"
    )
    assert _uno(db, sql) == 0
    for tabla, columna in (("facturas", "total"), ("pagos", "valor"), ("productos", "costo")):
        assert _uno(db, f"SELECT COUNT(*) FROM {tabla} WHERE typeof({columna}) != 'integer'") == 0


def test_pagos_suman_el_total_de_facturas_pagadas(db: sqlite3.Connection) -> None:
    sql = (
        "SELECT COUNT(*) FROM facturas f WHERE estado = 'PAGADA' AND total != "
        "(SELECT SUM(valor) FROM pagos WHERE factura_id = f.id)"
    )
    assert _uno(db, sql) == 0
    sql = (
        "SELECT COUNT(*) FROM pagos p JOIN facturas f ON f.id = p.factura_id "
        "WHERE f.estado != 'PAGADA'"
    )
    assert _uno(db, sql) == 0


def test_devoluciones_no_superan_lo_vendido(db: sqlite3.Connection) -> None:
    sql = (
        "SELECT COUNT(*) FROM devoluciones v JOIN factura_detalle d ON d.id = v.factura_detalle_id "
        "JOIN facturas f ON f.id = d.factura_id WHERE v.cantidad > d.cantidad "
        "OR v.fecha < f.fecha OR v.fecha > '2026-12-01'"
    )
    assert _uno(db, sql) == 0


def test_inventario_coherente_con_movimientos(db: sqlite3.Connection) -> None:
    assert _uno(db, "SELECT COUNT(*) FROM inventario WHERE existencias < 0") == 0
    sql = (
        "SELECT COUNT(*) FROM inventario i WHERE i.existencias != COALESCE((SELECT SUM(CASE "
        "WHEN m.tipo = 'SALIDA' THEN -m.cantidad ELSE m.cantidad END) "
        "FROM movimientos_inventario m "
        "WHERE m.bodega_id = i.bodega_id AND m.producto_id = i.producto_id), 0)"
    )
    assert _uno(db, sql) == 0


def test_datos_ficticios(db: sqlite3.Connection) -> None:
    assert _uno(db, "SELECT COUNT(*) FROM clientes WHERE email NOT LIKE '%@example.com'") == 0
    assert _uno(db, "SELECT COUNT(*) FROM promociones") > 0


def test_estacionalidad_diciembre_supera_febrero(db: sqlite3.Connection) -> None:
    dic = _uno(db, "SELECT COUNT(*) FROM facturas WHERE strftime('%m', fecha) = '12'")
    feb = _uno(db, "SELECT COUNT(*) FROM facturas WHERE strftime('%m', fecha) = '02'")
    assert dic > feb


def test_rendimiento_con_volumen_por_defecto(tmp_path: Path) -> None:
    ruta = tmp_path / "grande.db"
    inicio = time.perf_counter()
    filas = generar(ruta, seed=42, hasta=HASTA)
    assert time.perf_counter() - inicio < 15
    assert filas["facturas"] == 20_000
    assert ruta.stat().st_size < 30 * 1024 * 1024


def test_cli_dataset_omnicanal(tmp_path: Path) -> None:
    ruta = tmp_path / "cli.db"
    args = ["--dataset", "omnicanal", "--out", str(ruta), "--seed", "1", "--hasta", "2026-12-01"]
    assert main(args) == 0
    conn = sqlite3.connect(ruta)
    assert _uno(conn, "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'") == 26
    conn.close()
