"""Días completos en columnas que guardan también la hora.

`visita <= '2025-12-31'` compara con las 00:00 de ese día: deja fuera casi todo el 31 y no avisa.
Lo mismo pasa con `BETWEEN` y con `= 'día'`.
"""

import re
from collections.abc import Callable
from datetime import date, timedelta

from sqlglot import exp

_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
# Un texto con fechas ISO se compara igual que una fecha con hora.
_WITH_TIME = re.compile(r"datetime|timestamp|smalldatetime|n?(?:var)?char|n?text", re.I)


def whole_days(tree: exp.Expr, column_type: Callable[[exp.Column], str | None]) -> bool:
    """Cambia los finales de día por «antes del día siguiente». Devuelve si cambió algo."""
    changed = False
    for node in list(tree.find_all(exp.Between, exp.LTE, exp.EQ)):
        column = node.this
        if not isinstance(column, exp.Column):
            continue
        last = node.args.get("high") if isinstance(node, exp.Between) else node.expression
        following = _next_day(last)
        kind = column_type(column)
        if following is None or kind is None or not _WITH_TIME.match(kind):
            continue
        if isinstance(node, exp.EQ) and not re.match(r"datetime|timestamp|small", kind, re.I):
            continue  # en un texto, «= '2025-12-31'» puede ser justo lo que guarda
        before = exp.LT(this=column.copy(), expression=following)
        if isinstance(node, exp.LTE):
            node.replace(before)
        else:
            low = node.args["low"] if isinstance(node, exp.Between) else node.expression
            start = exp.GTE(this=column.copy(), expression=low.copy())
            node.replace(exp.paren(exp.and_(start, before)))
        changed = True
    return changed


def _next_day(node: exp.Expr | None) -> exp.Expr | None:
    """El día siguiente de `'2025-12-31'` o `DATE '2025-12-31'`, escrito igual."""
    if node is None:
        return None
    following = node.copy()
    literal = following
    if isinstance(following, exp.Cast) and following.to.this in (
        exp.DataType.Type.DATE,
        exp.DataType.Type.DATETIME,
        exp.DataType.Type.TIMESTAMP,
    ):
        literal = following.this
    if not isinstance(literal, exp.Literal) or not _DAY.fullmatch(literal.name):
        return None
    try:
        day = date.fromisoformat(literal.name) + timedelta(days=1)
    except (ValueError, OverflowError):
        return None
    literal.set("this", day.isoformat())
    return following
