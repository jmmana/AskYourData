"""Cuántos niveles separan una métrica de un nivel de la jerarquía («gerente regional»).

La IA sabe subir por `jefe_id`, pero cuenta mal los niveles, y con uno de más el resultado sale
vacío. Aquí se cuentan en la base, con consultas que pasan por el guardián y el filtro del rol.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.dimensions import level_as_filter
from app.agent.entities import Runner
from app.engine.catalog import PlanFilter
from app.semantic.schema import SemanticModel

MAX_LEVELS = 6  # cada nivel probado es una consulta


def join_path(
    model: SemanticModel, base: str, item: PlanFilter, parent: str, dialect: str, run: Runner
) -> str | None:
    """Las uniones desde la tabla de la métrica hasta ese nivel; `None` si no se pueden contar."""
    table, _, column = item.field.partition(".")
    links = [
        rel
        for rel in model.relationships
        if rel.from_.partition(".")[0] == base and rel.to.partition(".")[0] == table
    ]
    up = next(rel for rel in model.relationships if rel.from_ == parent)
    if base == table or len(links) != 1:
        return None
    foreign, key = links[0].from_.partition(".")[2], links[0].to.partition(".")[2]
    parent_key, parent_id = up.from_.partition(".")[2], up.to.partition(".")[2]
    joins = [f"JOIN {table} AS n0 ON {base}.{foreign} = n0.{key}"]
    for level in range(MAX_LEVELS):
        if level:
            joins.append(
                f"JOIN {table} AS n{level} ON n{level - 1}.{parent_key} = n{level}.{parent_id}"
            )
        query = exp.select(exp.column(column, f"n{level}")).from_(base)
        for join in joins:
            query = query.join(join.removeprefix("JOIN "))
        condition = exp.column(column, f"n{level}").eq(exp.Literal.string(str(item.value)))
        if run(query.where(condition).limit(1).sql(dialect=dialect)):
            return " ".join(joins)
    return None


def climb(sql: str, model: SemanticModel, question: str, dialect: str, run: Runner) -> str:
    """El SQL subiendo hasta el nivel que pide la pregunta, si la IA unió solo el primero.

    La unión con la tabla jerárquica pasa a ser la cadena completa y su alias queda en el nivel
    pedido, así que el resto de la consulta sigue valiendo. Si no se puede hacer con certeza,
    devuelve el mismo texto.
    """
    asked = _asked_level(model, question)
    if asked is None:
        return sql
    item, parent = asked
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    table, _, column = item.field.partition(".")
    used = [node for node in tree.find_all(exp.Table) if node.name.lower() == table.lower()]
    if len(used) != 1:
        return sql
    _start_from_base(used[0])
    if not isinstance(join := used[0].parent, exp.Join):
        return sql
    select, on, alias = join.parent, join.args.get("on"), used[0].alias_or_name
    if not isinstance(select, exp.Select) or not isinstance(on, exp.EQ):
        return sql
    sources = {node.alias_or_name.lower(): node.name for node in select.find_all(exp.Table)}
    ends = {
        end.table.lower(): end for end in (on.this, on.expression) if isinstance(end, exp.Column)
    }
    own = ends.pop(alias.lower(), None)
    base = sources.get(next(iter(ends), ""))
    if own is None or base is None or not _alias_is_free(tree, model, table, alias, join):
        return sql
    path = join_path(model, base, item, parent, dialect, run)
    levels = path.count("JOIN ") if path else 0
    if levels < 2 or any(f"n{level}" in sources for level in range(levels)):
        return sql
    up = next(rel for rel in model.relationships if rel.from_ == parent)
    parent_key, parent_id = up.from_.partition(".")[2], up.to.partition(".")[2]
    own.set("table", exp.to_identifier("n0"))
    join.set("this", exp.alias_(exp.to_table(table), "n0", table=True))
    chain = []
    for level in range(1, levels):
        name = alias if level == levels - 1 else f"n{level}"
        link = exp.column(parent_key, f"n{level - 1}").eq(exp.column(parent_id, name))
        chain.append(exp.Join(this=exp.alias_(exp.to_table(table), name, table=True), on=link))
    joins = select.args["joins"]
    place = next(i for i, node in enumerate(joins) if node is join)
    select.set("joins", [*joins[: place + 1], *chain, *joins[place + 1 :]])
    condition = exp.column(column, alias).eq(exp.Literal.string(str(item.value)))
    if condition not in list(select.find_all(exp.EQ)):
        select.where(condition, copy=False)
    return tree.sql(dialect=dialect)


def _start_from_base(table: exp.Table) -> None:
    """`FROM empleados JOIN facturas` pasa a `FROM facturas JOIN empleados`: da lo mismo."""
    start = table.parent
    if not isinstance(start, exp.From) or not isinstance(select := start.parent, exp.Select):
        return
    joins: list[exp.Join] = select.args.get("joins") or []
    if not joins or joins[0].side or joins[0].kind not in ("", "INNER"):
        return
    other = joins[0].this
    if isinstance(other, exp.Table):
        joins[0].set("this", table)
        start.set("this", other)


def _asked_level(model: SemanticModel, question: str) -> tuple[PlanFilter, str] | None:
    items = [
        PlanFilter(f"{table.name}.{column.name}", "=", value)
        for table in model.tables
        for column in table.columns
        for value in column.sample_values
    ]
    return level_as_filter(model, items, question)


def _alias_is_free(
    tree: exp.Expr, model: SemanticModel, table: str, alias: str, join: exp.Join
) -> bool:
    """Si ninguna otra unión depende de esa tabla y sus columnas llevan siempre el alias."""
    columns = next({c.name.lower() for c in t.columns} for t in model.tables if t.name == table)
    for node in tree.find_all(exp.Column):
        if not node.table and node.name.lower() in columns:
            return False
        owner = node.find_ancestor(exp.Join)
        if node.table.lower() == alias.lower() and owner is not None and owner is not join:
            return False
    return True
