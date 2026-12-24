"""Totales mezclados con una columna suelta, sin `GROUP BY`.

`SELECT sucursal_id, SUM(total) FROM facturas` falla en casi todas las bases, pero SQLite devuelve
una sola fila: el total de todo con una sucursal cualquiera al lado. Nada avisa que está mal.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


def ungrouped_column(sql: str, dialect: str) -> str | None:
    """La primera columna suelta que acompaña a un total sin `GROUP BY`, o `None`.

    Con un único `MIN` o `MAX`, SQLite toma la columna de la fila que lo cumple: eso sí responde.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    for select in tree.find_all(exp.Select):
        if select.args.get("group"):
            continue
        totals: list[exp.AggFunc] = []
        loose: list[exp.Column] = []
        for shown in select.expressions:
            for node in shown.walk(prune=lambda n: isinstance(n, exp.Query | exp.AggFunc)):
                if isinstance(node, exp.AggFunc) and not isinstance(node.parent, exp.Window):
                    totals.append(node)
                elif isinstance(node, exp.Column):
                    loose.append(node)
        order = select.args.get("order")
        if order is not None and not totals:
            # `SELECT fecha … ORDER BY SUM(total) LIMIT 1` sin agrupar: una fecha cualquiera.
            nodes = order.walk(prune=lambda n: isinstance(n, exp.Query | exp.AggFunc))
            totals = [
                n
                for n in nodes
                if isinstance(n, exp.AggFunc) and not isinstance(n.parent, exp.Window)
            ]
        if not totals or not loose:
            continue
        if len(totals) == 1 and isinstance(totals[0], exp.Min | exp.Max):
            continue
        return loose[0].sql(dialect=dialect)
    return None
