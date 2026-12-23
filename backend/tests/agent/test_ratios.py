import sqlite3

import pytest

from app.agent.ratios import real_division


def _value(sql: str) -> float:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "CREATE TABLE v (parte INTEGER, total INTEGER, mes INTEGER);"
        "INSERT INTO v VALUES (1, 8, 5), (2, 16, 5);"
    )
    return float(conn.execute(sql).fetchone()[0])


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT SUM(parte) / SUM(total) * 100 FROM v", 12.5),
        ("SELECT (SUM(parte) / NULLIF(SUM(total), 0)) * 100 FROM v", 12.5),
        ("SELECT parte / total FROM v", 0.125),
        ("SELECT SUM(parte) / 2 FROM v", 1.5),
        ("SELECT SUM(parte) - SUM(total) / SUM(mes) FROM v", 0.6),
        ("SELECT SUM(CAST(parte AS INTEGER)) / SUM(total) FROM v", 0.125),
        ("SELECT (SUM(total) - SUM(parte)) / SUM(total) FROM v", 0.875),
    ],
)
def test_una_proporcion_conserva_los_decimales(sql: str, expected: float) -> None:
    assert _value(real_division(sql, "sqlite")) == pytest.approx(expected)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT (mes + 2) / 3 FROM v",  # trimestre: cuenta con el entero
        "SELECT SUM(parte) * 100.0 / SUM(total) FROM v",
        "SELECT CAST(SUM(parte) AS REAL) / SUM(total) FROM v",
        "SELECT SUM(parte) FROM v",
        "SELECT esto no es sql (",
    ],
)
def test_lo_demas_queda_igual(sql: str) -> None:
    assert real_division(sql, "sqlite") == sql


def test_solo_cambia_donde_la_base_trunca() -> None:
    sql = "SELECT SUM(a) / SUM(b) FROM v"
    assert real_division(sql, "mysql") == sql
    for dialect in ("postgres", "tsql", "sqlite"):
        assert "1.0" in real_division(sql, dialect)
