"""Días completos en columnas con hora, en cualquier dialecto."""

import pytest
import sqlglot
from sqlglot import exp

from app.agent.sql_days import whole_days


def _fixed(condition: str, kind: str | None, dialect: str = "postgres") -> str:
    tree = sqlglot.parse_one(f"SELECT 1 FROM t WHERE {condition}", read=dialect)
    whole_days(tree, lambda column: kind)
    where = tree.find(exp.Where)
    assert where is not None
    return where.this.sql(dialect=dialect)


@pytest.mark.parametrize(
    ("condition", "kind", "expected"),
    [
        ("c <= '2025-12-31'", "TIMESTAMP", "c < '2026-01-01'"),
        ("c <= '2025-12-31'", "TEXT", "c < '2026-01-01'"),
        ("c <= CAST('2024-02-28' AS DATE)", "DATETIME2", "c < CAST('2024-02-29' AS DATE)"),
        (
            "c BETWEEN '2025-01-01' AND '2025-01-31'",
            "DATETIME",
            "(c >= '2025-01-01' AND c < '2025-02-01')",
        ),
        ("c = '2025-01-31'", "DATETIME", "(c >= '2025-01-31' AND c < '2025-02-01')"),
        ("c = '2025-01-31'", "TEXT", "c = '2025-01-31'"),
        ("c <= '2025-12-31'", "DATE", "c <= '2025-12-31'"),
        ("c <= '2025-12-31'", None, "c <= '2025-12-31'"),
        ("c <= '2025-12-31 23:59:59'", "TIMESTAMP", "c <= '2025-12-31 23:59:59'"),
        ("c <= '2025-13-45'", "TIMESTAMP", "c <= '2025-13-45'"),
    ],
)
def test_dias_completos(condition: str, kind: str | None, expected: str) -> None:
    assert _fixed(condition, kind) == expected
