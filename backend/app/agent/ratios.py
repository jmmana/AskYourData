"""Divisiones con decimales en el SQL de la IA.

En SQLite, PostgreSQL y SQL Server `entero / entero` da un entero: una participación de 0,13 sale
como 0 y la respuesta parece correcta. La IA a veces lo olvida, así que lo asegura el código.
"""

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError


def _integer(node: exp.Expression) -> bool:
    value = node.unnest()
    return isinstance(value, exp.Literal) and not value.is_string and "." not in str(value.this)


def _truncates_on_purpose(div: exp.Div) -> bool:
    """`(mes + 2) / 3` o `anio / 10`: partir una columna por un número fijo arma trimestres o
    décadas y cuenta con el entero. Un total entre un número fijo sí es una proporción."""
    return _integer(div.expression) and div.this.find(exp.AggFunc) is None


def _has_decimals(node: exp.Expression) -> bool:
    """Si ya trae decimales: `x * 100.0` o `CAST(x AS REAL)`."""
    if any(not lit.is_string and "." in str(lit.this) for lit in node.find_all(exp.Literal)):
        return True
    return any(not cast.to.is_type(*exp.DataType.INTEGER_TYPES) for cast in node.find_all(exp.Cast))


def real_division(sql: str, dialect: str) -> str:
    """El SQL con decimales en sus divisiones; el mismo texto si no hay nada que cambiar."""
    if not Dialect.get_or_raise(dialect).TYPED_DIVISION:
        return sql  # la base ya divide con decimales
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql  # lo rechaza el guardián, con su mensaje
    changed = False
    for div in list(tree.find_all(exp.Div)):
        if _truncates_on_purpose(div) or _has_decimals(div.this) or _has_decimals(div.expression):
            continue
        left = div.this if isinstance(div.this, exp.Paren) else exp.paren(div.this)
        div.set("this", exp.Mul(this=left.copy(), expression=exp.Literal.number("1.0")))
        changed = True
    return tree.sql(dialect=dialect) if changed else sql
