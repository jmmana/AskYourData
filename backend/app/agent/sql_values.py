"""Ajustes deterministas al SQL de la IA: valores reales, fecha de hoy, divisiones y superlativos.

Son errores que no dan un fallo sino una cifra falsa: `cargo = 'director comercial'` no encuentra
«Director comercial», `DATE('now')` usa el reloj UTC de la base y no el día de la empresa, y dos
enteros divididos pierden los decimales. Además, «el producto más caro» sale con su precio aunque la
IA solo haya pedido el nombre. Se corrigen sin volver a llamar a la IA.

Quien llama valida el SQL con el guardián antes **y** después: esto no es una regla de seguridad.
"""

from collections.abc import Callable, Iterator
from datetime import date

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.entities import Runner, agreeing_values, equal_values, text_column
from app.agent.sql_days import whole_days
from app.semantic.schema import SemanticModel

MAX_LOOKUPS = 5  # cada valor buscado es una consulta a la base
_DAY_FUNCTIONS = {"date", "strftime", "julianday"}
_INTEGER_DIVISION = {"sqlite", "postgres", "tsql"}


def adjust_sql(
    sql: str, model: SemanticModel, dialect: str, today: date, run: Runner | None
) -> str:
    """`sql` con los ajustes, o el mismo texto si no hace falta ninguno.

    `run` busca valores en la base; sin él (la fuente no ejecuta consultas) no se tocan los textos.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    changed = _fix_today(tree, dialect, today)
    changed |= whole_days(tree, _types(tree, model))
    if dialect in _INTEGER_DIVISION:
        changed |= _fix_division(tree)
    changed |= _show_order_value(tree, model)
    if run is not None:
        changed |= _fix_values(tree, model, run)
    return tree.sql(dialect=dialect) if changed else sql


def _types(tree: exp.Expr, model: SemanticModel) -> Callable[[exp.Column], str | None]:
    """El tipo de cada columna del SQL según el modelo; `None` si no se sabe de qué tabla sale."""
    names = _table_names(tree, model)
    types = {f"{t.name}.{c.name}": c.type for t in model.tables for c in t.columns}
    return lambda column: types.get(column_field(column, names, model) or "")


def _table_names(tree: exp.Expr, model: SemanticModel) -> dict[str, str]:
    """Tablas del modelo por su nombre en minúsculas, sin las que tapa un CTE."""
    names = {t.name.lower(): t.name for t in model.tables}
    for cte in tree.find_all(exp.CTE):
        names.pop(cte.alias_or_name.lower(), None)
    return names


def _fix_today(tree: exp.Expr, dialect: str, today: date) -> bool:
    """`CURRENT_DATE` y el `'now'` de SQLite pasan a ser el día de hoy en la zona del modelo."""
    day = exp.Literal.string(today.isoformat())
    nodes: list[tuple[exp.Expr, exp.Expr]] = [
        (node, exp.cast(day.copy(), "date")) for node in tree.find_all(exp.CurrentDate)
    ]
    if dialect == "sqlite":
        # sqlglot lee `DATE('now')` y `STRFTIME(f, 'now')` como la hora actual en UTC.
        nodes += [
            (node, day.copy())
            for node in tree.find_all(exp.AtTimeZone)
            if isinstance(node.this, exp.CurrentTimestamp)
        ]
        # Con más argumentos, la función queda tal cual. Con `'localtime'` la IA ya ajusta la zona,
        # y `DATETIME('now')` pide también la hora: esas no se tocan.
        for call in tree.find_all(exp.Anonymous):
            words = [a for a in call.expressions if isinstance(a, exp.Literal) and a.is_string]
            names = {word.name.lower() for word in words}
            if call.name.lower() in _DAY_FUNCTIONS and not names & {"localtime", "utc"}:
                nodes += [(word, day.copy()) for word in words if word.name.lower() == "now"]
    for node, value in nodes:
        node.replace(value)
    return bool(nodes)


def _fix_division(tree: exp.Expr) -> bool:
    """`SUM(a) / COUNT(*)` con decimales. Solo entre agregados: `(mes - 1) / 3` busca el entero."""
    changed = False
    for node in list(tree.find_all(exp.Div)):
        left, right = node.left, node.right
        if left.find(exp.AggFunc) is None or right.find(exp.AggFunc) is None:
            continue
        if any(_has_decimals(side) for side in (left, right)):
            continue
        node.set("this", exp.Mul(this=exp.paren(left.copy()), expression=exp.Literal.number("1.0")))
        changed = True
    return changed


def _show_order_value(tree: exp.Expr, model: SemanticModel) -> bool:
    """Añade al resultado la cifra o la fecha por la que se eligen las primeras filas."""
    if not isinstance(tree, exp.Select) or tree.args.get("distinct"):
        return False
    order = tree.args.get("order")
    if order is None or not (tree.args.get("limit") or tree.args.get("fetch")):
        return False
    value = order.expressions[0].this
    if tree.is_star or any(p.find(exp.Window) for p in (value, *tree.expressions)):
        return False
    shown = {p.alias_or_name.lower() for p in tree.expressions}
    shown |= {p.unalias().sql().lower() for p in tree.expressions}
    if isinstance(value, exp.Column):
        names = _table_names(tree, model)
        field = column_field(value, names, model)
        roles = {f"{t.name}.{c.name}": c.role for t in model.tables for c in t.columns}
        if field is None or roles[field] not in ("measure", "time"):
            return False
        if value.name.lower() in shown:
            return False
        tree.append("expressions", value.copy())
        return True
    if value.find(exp.AggFunc) is None or value.sql().lower() in shown or "valor" in shown:
        return False
    tree.append("expressions", exp.alias_(value.copy(), "valor"))
    return True


def _has_decimals(node: exp.Expr) -> bool:
    return node.find(exp.Cast, exp.Avg) is not None or any(
        not literal.is_string and "." in literal.name for literal in node.find_all(exp.Literal)
    )


def _fix_values(tree: exp.Expr, model: SemanticModel, run: Runner) -> bool:
    """Cambia un texto inexistente por el único igual salvo tildes, mayúsculas, plural y género."""
    names = _table_names(tree, model)
    changed = False
    known: dict[tuple[str, str], list[str]] = {}
    for column, literal in text_filters(tree):
        field = column_field(column, names, model)
        if field is None or text_column(model, field) is None:
            continue
        key = (field, literal.name)
        if key not in known:
            if len(known) >= MAX_LOOKUPS:
                break
            known[key] = equal_values(field, literal.name, run) or agreeing_values(
                field, literal.name, run
            )
        values = known[key]
        if len(values) == 1 and values[0] != literal.name:
            literal.replace(exp.Literal.string(values[0]))
            changed = True
    return changed


def text_filters(tree: exp.Expr) -> Iterator[tuple[exp.Column, exp.Literal]]:
    pairs: list[tuple[exp.Expr, exp.Expr]] = []
    for node in tree.find_all(exp.EQ, exp.NEQ):
        pairs += [(node.this, node.expression), (node.expression, node.this)]
    for listed in tree.find_all(exp.In):
        pairs += [(listed.this, value) for value in listed.expressions]
    for column, value in pairs:
        if not isinstance(column, exp.Column) or not isinstance(value, exp.Literal):
            continue
        if value.is_string and value.name.strip():
            yield column, value


def column_field(column: exp.Column, names: dict[str, str], model: SemanticModel) -> str | None:
    """`tabla.columna` del modelo; `None` si no se sabe con certeza de qué tabla sale."""
    select = column.find_ancestor(exp.Select)
    if select is None:
        return None
    from_ = select.args.get("from_") or select.args.get("from")
    joins: list[exp.Join] = select.args.get("joins") or []
    sources = [s.this for s in (from_, *joins) if s is not None]
    tables = {
        s.alias_or_name.lower(): names[s.name.lower()]
        for s in sources
        if isinstance(s, exp.Table) and s.name.lower() in names
    }
    if column.table:
        owners = [tables[column.table.lower()]] if column.table.lower() in tables else []
    elif len(tables) == len(sources):
        wanted = column.name.lower()
        having = {t.name for t in model.tables if any(c.name.lower() == wanted for c in t.columns)}
        owners = [table for table in tables.values() if table in having]
    else:
        owners = []  # podría ser de una subconsulta o de un CTE
    if len(owners) != 1:
        return None
    table = next(t for t in model.tables if t.name == owners[0])
    real = next((c.name for c in table.columns if c.name.lower() == column.name.lower()), None)
    return f"{table.name}.{real}" if real else None
