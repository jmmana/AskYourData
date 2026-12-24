"""Un total con una columna suelta y sin agrupar da una fila cualquiera en SQLite."""

import pytest

from app.agent.grouping import ungrouped_column


@pytest.mark.parametrize(
    ("sql", "column"),
    [
        ("SELECT sucursal_id, SUM(total) FROM facturas", "sucursal_id"),
        ("SELECT s.v FROM (SELECT f.canal, COUNT(*) AS v FROM facturas f) s", "f.canal"),
        ("SELECT canal, MIN(total), MAX(total) FROM facturas", "canal"),
        ("SELECT sucursal_id, SUM(total) FROM facturas GROUP BY sucursal_id", None),
        ("SELECT SUM(total) * 1.0 / COUNT(*) FROM facturas", None),
        ("SELECT nombre, MAX(precio) FROM productos", None),
        ("SELECT id, SUM(total) OVER (PARTITION BY canal) FROM facturas", None),
        ("SELECT nombre, (SELECT SUM(total) FROM facturas) FROM sucursales", None),
        ("SELECT fecha FROM facturas ORDER BY SUM(total) DESC LIMIT 1", "fecha"),
        ("SELECT fecha FROM facturas GROUP BY fecha ORDER BY SUM(total) DESC LIMIT 1", None),
        ("SELECT id FROM facturas ORDER BY SUM(total) OVER (PARTITION BY canal)", None),
        ("SELECT (", None),
    ],
)
def test_columna_sin_agrupar(sql: str, column: str | None) -> None:
    assert ungrouped_column(sql, "sqlite") == column
