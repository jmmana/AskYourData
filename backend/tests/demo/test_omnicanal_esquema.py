import sqlite3
from collections.abc import Iterator

import pytest

from app.demo.omnicanal_esquema import TABLAS, crear_esquema


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = sqlite3.connect(":memory:")
    crear_esquema(c)
    yield c
    c.close()


def test_tiene_26_tablas(conn: sqlite3.Connection) -> None:
    filas = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    assert sorted(f[0] for f in filas) == sorted(TABLAS)
    assert len(TABLAS) == 26


def test_llaves_foraneas_apuntan_a_tablas_existentes(conn: sqlite3.Connection) -> None:
    total = 0
    for tabla in TABLAS:
        for fila in conn.execute(f"PRAGMA foreign_key_list({tabla})"):
            assert fila[2] in TABLAS
            total += 1
    assert total >= 25


def test_cada_llave_foranea_tiene_indice(conn: sqlite3.Connection) -> None:
    for tabla in TABLAS:
        indexadas: set[str] = set()
        for idx in conn.execute(f"PRAGMA index_list({tabla})").fetchall():
            cols = [c[2] for c in conn.execute(f"PRAGMA index_info({idx[1]})")]
            indexadas.add(cols[0])
        pk = [c[1] for c in conn.execute(f"PRAGMA table_info({tabla})") if c[5] == 1]
        indexadas.update(pk)
        for fila in conn.execute(f"PRAGMA foreign_key_list({tabla})"):
            assert fila[3] in indexadas, f"{tabla}.{fila[3]} sin índice"


def test_cadena_de_7_niveles(conn: sqlite3.Connection) -> None:
    """región → ciudad → sucursal → factura → detalle → producto → categoría → padre."""
    cadena = [
        ("ciudades", "regiones"),
        ("sucursales", "ciudades"),
        ("facturas", "sucursales"),
        ("factura_detalle", "facturas"),
        ("productos", "categorias"),
        ("categorias", "categorias"),
    ]
    for hijo, padre in cadena:
        destinos = {f[2] for f in conn.execute(f"PRAGMA foreign_key_list({hijo})")}
        assert padre in destinos
    assert "productos" in {f[2] for f in conn.execute("PRAGMA foreign_key_list(factura_detalle)")}


def test_jerarquia_de_categorias_de_cuatro_niveles(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        INSERT INTO categorias VALUES (1, NULL, 'Tecnología', 1), (2, 1, 'Computación', 2),
            (3, 2, 'Portátiles', 3), (4, 3, 'Gamer', 4);
        """
    )
    filas = conn.execute(
        """
        WITH RECURSIVE ruta(id, nivel) AS (
            SELECT id, 1 FROM categorias WHERE padre_id IS NULL
            UNION ALL
            SELECT c.id, r.nivel + 1 FROM categorias c JOIN ruta r ON c.padre_id = r.id
        )
        SELECT MAX(nivel) FROM ruta
        """
    ).fetchone()
    assert filas[0] == 4


def test_las_llaves_foraneas_se_aplican(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO ciudades VALUES (1, 99, 'Bogotá')")
