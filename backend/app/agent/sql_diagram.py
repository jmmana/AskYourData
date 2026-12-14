"""Diagrama de la consulta: el SQL final en piezas que la interfaz dibuja.

Lee el SQL ya validado con sqlglot y devuelve las tablas con solo las columnas que usa (y para
qué), las uniones con las columnas exactas que unen, los filtros, la agrupación, el orden, el
límite y las columnas del resultado. Los tipos y las llaves salen del modelo semántico; las
columnas ocultas nunca se nombran ni se cuentan. Si el SQL no se puede leer, no hay diagrama:
el turno sigue igual.
"""

import logging

import sqlglot
from sqlglot import exp

from app.agent.events import (
    ColumnUse,
    DiagramColumn,
    DiagramJoin,
    DiagramOutput,
    DiagramTable,
    SqlDiagram,
)
from app.semantic.schema import SemanticModel, Table

logger = logging.getLogger(__name__)

_JOIN_KINDS = ("LEFT", "RIGHT", "FULL", "CROSS")


class _Usage:
    """Columnas usadas por tabla, en el orden en que aparecen."""

    def __init__(self) -> None:
        self.columns: dict[str, dict[str, DiagramColumn]] = {}

    def add(
        self,
        table: str,
        column: str,
        use: ColumnUse,
        *,
        aggregate: str | None = None,
        alias: str | None = None,
    ) -> None:
        found = self.columns.setdefault(table, {}).setdefault(column, DiagramColumn(name=column))
        if use not in found.uses:
            found.uses.append(use)
        if aggregate and found.aggregate is None:
            found.aggregate = aggregate
        if alias and found.alias is None and alias != column:
            found.alias = alias


def _text(node: exp.Expression, dialect: str) -> str:
    return " ".join(node.sql(dialect=dialect).split())


def _limit(select: exp.Select) -> int | None:
    node = select.args.get("limit")
    value = node.args.get("expression") if isinstance(node, exp.Limit) else None
    if isinstance(value, exp.Literal) and value.is_int:
        return int(value.this)
    return None


def _join_kind(join: exp.Join) -> str:
    side = (join.side or "").upper()
    kind = (join.kind or "").upper()
    if side in _JOIN_KINDS:
        return side
    return "CROSS" if kind == "CROSS" else "INNER"


def describe_sql(sql: str, dialect: str, model: SemanticModel) -> SqlDiagram | None:
    """El diagrama del SQL final, o `None` si no se puede leer."""
    try:
        return _describe(sql, dialect, model)
    except Exception:  # el diagrama es un extra: nunca rompe el turno
        logger.debug("No se pudo armar el diagrama del SQL", exc_info=True)
        return None


def _describe(sql: str, dialect: str, model: SemanticModel) -> SqlDiagram | None:
    tree = sqlglot.parse_one(sql, read=dialect)
    select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if select is None:
        return None

    model_tables = {t.name.lower(): t for t in model.tables}
    # Cada aparición de una tabla es una caja propia: `ref` es su alias (o su nombre si no
    # tiene), así una tabla unida dos veces (`sucursales s` y `sucursales su`) no se mezcla.
    order: list[str] = []  # refs en orden de aparición
    names: dict[str, str] = {}  # ref → nombre de la tabla
    shown_alias: dict[str, str | None] = {}
    refs: dict[str, str] = {}  # alias o nombre (en minúsculas) → ref

    def register(source: exp.Expression | None) -> str | None:
        if not isinstance(source, exp.Table):
            return None
        ref = source.alias or source.name
        while ref in names:
            ref += "'"
        order.append(ref)
        names[ref] = source.name
        shown_alias[ref] = source.alias or None
        refs[ref.lower()] = ref
        refs.setdefault(source.name.lower(), ref)
        return ref

    from_ = select.args.get("from_") or select.args.get("from")
    if isinstance(from_, exp.From):
        register(from_.this)
    joins: list[tuple[exp.Join, str | None]] = [
        (join, register(join.this)) for join in select.args.get("joins") or []
    ]
    if not order:
        return None

    def table_of(column: exp.Column) -> str | None:
        if column.table:
            return refs.get(column.table.lower())
        if len(order) == 1:
            return order[0]
        owners = [
            ref
            for ref in order
            if (t := model_tables.get(names[ref].lower())) is not None
            and any(c.name.lower() == column.name.lower() for c in t.columns)
        ]
        return owners[0] if len(owners) == 1 else None

    usage = _Usage()
    outputs: list[DiagramOutput] = []
    for projection in select.expressions:
        name = projection.alias_or_name
        outputs.append(DiagramOutput(name=name, expression=_text(projection.unalias(), dialect)))
        for column in projection.find_all(exp.Column):
            table = table_of(column)
            if table is None:
                continue
            agg = column.find_ancestor(exp.AggFunc)
            if agg is not None:
                usage.add(table, column.name, "aggregate", aggregate=agg.key.upper(), alias=name)
            else:
                usage.add(table, column.name, "select", alias=name)

    diagram_joins: list[DiagramJoin] = []
    previous = order[0]
    for join, right in joins:
        if right is None:
            continue
        on = join.args.get("on")
        left_table, left_col, right_col = previous, None, None
        if isinstance(on, exp.Expression):
            for column in on.find_all(exp.Column):
                table = table_of(column)
                if table is not None:
                    usage.add(table, column.name, "join")
            pair = next(
                (
                    (e.left, e.right)
                    for e in on.find_all(exp.EQ)
                    if isinstance(e.left, exp.Column) and isinstance(e.right, exp.Column)
                ),
                None,
            )
            if pair is not None:
                one, two = pair
                a, b = table_of(one), table_of(two)
                # El lado que no es la tabla nueva es el que ya estaba en la consulta.
                if b == right and a is not None:
                    left_table, left_col, right_col = a, one.name, two.name
                elif a == right and b is not None:
                    left_table, left_col, right_col = b, two.name, one.name
        diagram_joins.append(
            DiagramJoin(
                kind=_join_kind(join),
                left_ref=left_table,
                left_column=left_col,
                right_ref=right,
                right_column=right_col,
                condition=_text(on, dialect) if isinstance(on, exp.Expression) else "",
            )
        )
        previous = right

    filters: list[str] = []
    for clause in ("where", "having"):
        node = select.args.get(clause)
        if node is None:
            continue
        condition = node.this
        parts = condition.flatten() if isinstance(condition, exp.And) else [condition]
        for part in parts:
            if not isinstance(part, exp.Expression):
                continue
            filters.append(_text(part, dialect))
            for column in part.find_all(exp.Column):
                if (table := table_of(column)) is not None:
                    usage.add(table, column.name, "filter")

    def listed(clause: str, use: ColumnUse) -> list[str]:
        node = select.args.get(clause)
        if node is None:
            return []
        items = []
        for item in node.expressions:
            items.append(_text(item, dialect))
            for column in item.find_all(exp.Column):
                if (table := table_of(column)) is not None:
                    usage.add(table, column.name, use)
        return items

    group_by = listed("group", "group")
    order_by = listed("order", "order")

    tables = [_table(ref, names[ref], shown_alias[ref], usage, model_tables) for ref in order]
    return SqlDiagram(
        tables=tables,
        joins=diagram_joins,
        filters=filters,
        group_by=group_by,
        order_by=order_by,
        limit=_limit(select),
        outputs=outputs,
    )


def _table(
    ref: str, name: str, alias: str | None, usage: _Usage, model_tables: dict[str, Table]
) -> DiagramTable:
    used = usage.columns.get(ref, {})
    table = model_tables.get(name.lower())
    if table is None:
        return DiagramTable(ref=ref, name=name, alias=alias, columns=list(used.values()))
    visible = [c for c in table.columns if not c.hidden]
    keys = {k.lower() for k in table.primary_key}
    columns: list[DiagramColumn] = []
    for column in visible:  # en el orden del modelo
        found = used.get(column.name) or next(
            (v for k, v in used.items() if k.lower() == column.name.lower()), None
        )
        if found is None:
            continue
        found.type = column.type
        found.key = column.name.lower() in keys or "join" in found.uses
        columns.append(found)
    return DiagramTable(
        ref=ref,
        name=name,
        alias=alias,
        columns=columns,
        other_columns=len(visible) - len(columns),
    )
