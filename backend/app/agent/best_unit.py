"""«¿Qué día se vendió más?» respondido con un registro suelto en vez del día completo.

`SELECT fecha, total … ORDER BY total DESC LIMIT 1` da el registro más alto. Si la tabla tiene
varios por día (uno por sucursal, por factura, por habitación), ese no es el mejor día, y nada
avisa que la cifra es de una parte. Lo mismo pasa al agrupar por una fecha que guarda la hora: cada
segundo es un grupo distinto.
"""

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.dimensions import ranked_grain
from app.engine.catalog import normalize
from app.semantic.schema import SemanticModel, Table

_UNITS = {
    "day": "un día",
    "week": "una semana",
    "month": "un mes",
    "quarter": "un trimestre",
    "year": "un año",
}

# «El pago más alto», «the largest payment»: un solo registro, no el total del día.
_ONE_RECORD = re.compile(
    r"\b(?:mas|menos) (?:alt|baj|car|barat|costos|pequen)[oa]\b|\b(?:mas|menos) grande\b"
    r"|\b(?:highest|lowest|largest|smallest|biggest|cheapest|most expensive)"
    r"(?: single)? (?!\w*s\b)\w+"
)
_BY_DAY = re.compile(
    r"\b(?:por|cada) dias?\b|\bdiari[oa]s?\b|\bdaily\b|\b(?:by|per|each|every) day\b"
)
_WITH_TIME = re.compile(r"datetime|timestamp|smalldatetime", re.I)
_TEXT = re.compile(r"n?(?:var)?char|n?text", re.I)
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def single_record(sql: str, model: SemanticModel, question: str, dialect: str) -> str | None:
    """Qué corregir si la consulta compara registros y la pregunta, días (o meses, o años)."""
    grain = ranked_grain(question)
    if grain is None or _ONE_RECORD.search(normalize(question)):
        return None
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    tables = {table.name.lower(): table for table in model.tables}
    for select in tree.find_all(exp.Select):
        if select.args.get("group"):
            continue
        sources = _sources(select, tables)
        ranked = _ranked_measure(select, sources)
        times = [c for e in select.expressions for c in _columns(e, sources, "time")]
        if ranked is None or not times:
            continue
        if grain == "day" and any(table.primary_key == [name] for table, name in times):
            continue  # la fecha es la llave: hay un solo registro por día
        return (
            f"La consulta compara registros sueltos por «{ranked}» y la pregunta compara el "
            f"resultado de {_UNITS[grain]}, que puede tener varios registros. Agrupa por esa "
            "unidad de tiempo y ordena por el total con SUM; usa MAX o MIN solo si la pregunta "
            "habla de un único registro, y AVG si es una medida que no se suma"
        )
    return None


def _sources(select: exp.Select, tables: dict[str, Table]) -> dict[str, Table]:
    """Las tablas del modelo que lee la consulta, por su alias; vacío si lee otra cosa.

    Una subconsulta o un CTE puede venir ya agrupado por día.
    """
    start = select.args.get("from_") or select.args.get("from")
    joins = [join.this for join in select.args.get("joins") or []]
    found: dict[str, Table] = {}
    for node in (start and start.this, *joins):
        if not isinstance(node, exp.Table) or node.name.lower() not in tables:
            return {}
        found[node.alias_or_name.lower()] = tables[node.name.lower()]
    return found


def _ranked_measure(select: exp.Select, sources: dict[str, Table]) -> str | None:
    """La medida por la que se elige un registro: `ORDER BY total LIMIT n` o `MAX(total)`."""
    totals = [
        node
        for shown in select.expressions
        for node in shown.walk(prune=lambda n: isinstance(n, exp.Query))
        if isinstance(node, exp.AggFunc)
    ]
    if totals:
        # Sin agrupar, SQLite muestra la fecha del registro que tiene el máximo.
        if len(totals) > 1 or not isinstance(totals[0], exp.Max | exp.Min):
            return None
        key: exp.Expr = totals[0]
    else:
        order = select.args.get("order")
        if order is None or not (select.args.get("limit") or select.args.get("fetch")):
            return None
        key = order.expressions[0].this
        if isinstance(key, exp.Literal) and key.is_int:
            position = int(key.this) - 1
            if not 0 <= position < len(select.expressions):
                return None
            key = select.expressions[position]
        elif isinstance(key, exp.Column) and not key.table:
            aliases = {e.alias.lower(): e.this for e in select.expressions if e.alias}
            key = aliases.get(key.name.lower(), key)
        if key.find(exp.AggFunc, exp.Query) is not None:
            return None
    measures = _columns(key, sources, "measure")
    return measures[0][1] if measures else None


def _columns(node: exp.Expr, sources: dict[str, Table], role: str) -> list[tuple[Table, str]]:
    """Las columnas del modelo con ese rol que usa la expresión."""
    return [
        (table, column.name)
        for used in node.find_all(exp.Column)
        for alias, table in sources.items()
        if not used.table or used.table.lower() == alias
        for column in table.columns
        if column.name.lower() == used.name.lower() and column.role == role
    ]


def by_day(sql: str, model: SemanticModel, question: str, dialect: str) -> str:
    """Agrupa por el día y no por el instante, si la pregunta habla de días; si no, el mismo SQL."""
    if ranked_grain(question) != "day" and not _BY_DAY.search(normalize(question)):
        return sql
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    tables = {table.name.lower(): table for table in model.tables}
    changed = False
    for select in list(tree.find_all(exp.Select)):
        group = select.args.get("group")
        sources = _sources(select, tables)
        if group is None or not sources:
            continue
        for item in list(group.expressions):
            instant = _shown(select, item)
            if isinstance(instant, exp.Column) and _has_time(select, instant, sources):
                _cut_to_day(select, instant, dialect)
                changed = True
    return tree.sql(dialect=dialect) if changed else sql


def _shown(select: exp.Select, item: exp.Expr) -> exp.Expr:
    """Lo que agrupa `item`, que puede ser una posición o un alias del resultado."""
    if isinstance(item, exp.Literal) and item.is_int:
        position = int(item.this) - 1
        if 0 <= position < len(select.expressions):
            shown: exp.Expr = select.expressions[position]
            return shown.unalias()
    if isinstance(item, exp.Column) and not item.table:
        aliases: dict[str, exp.Expr] = {
            e.alias.lower(): e.this for e in select.expressions if e.alias
        }
        return aliases.get(item.name.lower(), item)
    return item


def _has_time(select: exp.Select, column: exp.Column, sources: dict[str, Table]) -> bool:
    """Si la columna guarda la hora: por su tipo o, en un texto, porque se filtra como fecha."""
    kinds = {
        found.type or ""
        for alias, table in sources.items()
        if not column.table or column.table.lower() == alias
        for found in table.columns
        if found.name.lower() == column.name.lower()
    }
    if len(kinds) != 1:
        return False
    kind = kinds.pop()
    if _WITH_TIME.match(kind):
        return True
    where = select.args.get("where")
    if not _TEXT.match(kind) or where is None:
        return False
    return any(
        side.name.lower() == column.name.lower()
        and any(_ISO_DAY.match(text.name) for text in node.find_all(exp.Literal))
        for node in where.find_all(exp.GTE, exp.GT, exp.LT, exp.LTE, exp.Between)
        for side in (node.this,)
        if isinstance(side, exp.Column)
    )


def _cut_to_day(select: exp.Select, column: exp.Column, dialect: str) -> None:
    """Cambia la columna por su día en el resultado, la agrupación y el orden."""
    wanted = column.sql().lower()
    for shown in list(select.expressions):
        if isinstance(shown, exp.Column) and shown.sql().lower() == wanted:
            shown.replace(exp.alias_(shown.copy(), shown.name))
    parts = [*select.expressions, select.args["group"], select.args.get("order")]
    for part in parts:
        if part is None:
            continue
        for node in list(part.walk(prune=lambda n: isinstance(n, exp.Query | exp.AggFunc))):
            if isinstance(node, exp.Column) and node.sql().lower() == wanted:
                node.replace(_day(node.copy(), dialect))


def _day(column: exp.Expr, dialect: str) -> exp.Expr:
    if dialect in ("sqlite", "oracle"):
        # `CAST(… AS DATE)` da un número en SQLite y conserva la hora en Oracle.
        name = "DATE" if dialect == "sqlite" else "TRUNC"
        return exp.Anonymous(this=name, expressions=[column])
    return exp.cast(column, "date")
