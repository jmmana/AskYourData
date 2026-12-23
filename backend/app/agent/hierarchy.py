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
    """El SQL subiendo hasta el nivel que pide la pregunta, si la IA no unió los que son.

    La unión con la tabla jerárquica pasa a ser la cadena completa y su alias queda en el nivel
    pedido, así que el resto de la consulta sigue valiendo. Si no se puede hacer con certeza,
    devuelve el mismo texto.
    """
    asked = asked_level(model, question)
    if asked is None:
        return sql
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    return climb_tree(tree, model, *asked, dialect, run) or sql


def climb_tree(
    tree: exp.Expr,
    model: SemanticModel,
    item: PlanFilter,
    parent: str,
    dialect: str,
    run: Runner,
) -> str | None:
    """Como `climb`, con el nivel ya conocido; `None` si no se cambia nada."""
    table, _, column = item.field.partition(".")
    used = [node for node in tree.find_all(exp.Table) if node.name.lower() == table.lower()]
    if len(used) > 1:
        return _fit(tree, used, model, item, parent, dialect, run)
    if not used:
        return None
    _start_from_base(used[0])
    if not isinstance(join := used[0].parent, exp.Join):
        return None
    select, on, alias = join.parent, join.args.get("on"), used[0].alias_or_name
    if not isinstance(select, exp.Select) or not isinstance(on, exp.EQ):
        return None
    sources = {node.alias_or_name.lower(): node.name for node in select.find_all(exp.Table)}
    ends = {
        end.table.lower(): end for end in (on.this, on.expression) if isinstance(end, exp.Column)
    }
    own = ends.pop(alias.lower(), None)
    base = sources.get(next(iter(ends), ""))
    if own is None or base is None or not _alias_is_free(tree, model, table, alias, join):
        return None
    path = join_path(model, base, item, parent, dialect, run)
    levels = path.count("JOIN ") if path else 0
    if levels < 2 or any(f"n{level}" in sources for level in range(levels)):
        return None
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
    _only_level(select, alias, item)
    return tree.sql(dialect=dialect)


def _only_level(select: exp.Select, alias: str, item: PlanFilter) -> None:
    column = item.field.partition(".")[2]
    condition = exp.column(column, alias).eq(exp.Literal.string(str(item.value)))
    if condition not in list(select.find_all(exp.EQ)):
        select.where(condition, copy=False)


def _fit(
    tree: exp.Expr,
    used: list[exp.Table],
    model: SemanticModel,
    item: PlanFilter,
    parent: str,
    dialect: str,
    run: Runner,
) -> str | None:
    """La consulta ya sube por la jerarquía, pero no hasta el nivel: añade o quita uniones.

    El cambio va justo debajo del último alias, que así pasa a ser el nivel pedido. `None` si no
    hace falta o si las uniones no forman una sola cadena desde la tabla de la métrica.
    """
    table = item.field.partition(".")[0]
    up = next(rel for rel in model.relationships if rel.from_ == parent)
    parent_key, parent_id = up.from_.partition(".")[2], up.to.partition(".")[2]
    select = used[0].find_ancestor(exp.Select)
    if select is None or any(node.find_ancestor(exp.Select) is not select for node in used):
        return None
    sources = {node.alias_or_name.lower(): node.name for node in select.find_all(exp.Table)}
    names = {node.alias_or_name.lower() for node in used}
    above: dict[str, tuple[str, exp.Join, exp.Column, exp.Column]] = {}
    starts: list[tuple[str, str]] = []  # (tabla de la métrica, primer alias)
    for join in select.args.get("joins") or []:
        on = join.args.get("on")
        if not isinstance(on, exp.EQ):
            continue
        for low, high in ((on.this, on.expression), (on.expression, on.this)):
            if not isinstance(low, exp.Column) or not isinstance(high, exp.Column):
                continue
            below, top = low.table.lower(), high.table.lower()
            if top not in names:
                continue
            if below in names:
                if (low.name.lower(), high.name.lower()) == (parent_key, parent_id):
                    above[below] = (top, join, low, high)
            elif _links(model, f"{sources.get(below)}.{low.name}", f"{table}.{high.name}"):
                starts.append((sources[below], top))
    if len(starts) != 1 or len(above) != len(names) - 1:
        return None
    base, alias = starts[0]
    last = None
    seen = [alias]
    while alias in above:
        last = above[alias]
        alias = last[0]
        if alias in seen:
            return None
        seen.append(alias)
    if last is None or set(seen) != names:
        return None
    if _drop_above(tree, select, seen, item, above):
        return climb_tree(tree, model, item, parent, dialect, run)
    path = join_path(model, base, item, parent, dialect, run)
    levels = path.count("JOIN ") if path else 0
    if 2 <= levels < len(seen):
        if not _shorten(tree, select, seen, levels, above):
            return None
        _only_level(select, last[3].table, item)
        return tree.sql(dialect=dialect)
    missing = levels - len(seen)
    extra = [f"nivel{number}" for number in range(1, missing + 1)]
    _, join, low, high = last
    joined = join.this.alias_or_name.lower()
    if missing < 1 or not _is_plain(join, left=joined == alias) or set(extra) & set(sources):
        return None
    top_name, chain = high.table, []
    if joined == alias:  # la unión añade el nivel de arriba: se sube desde el de abajo
        for name in extra:
            chain.append(_link(table, name, low.copy(), exp.column(parent_id, name), join.side))
            low.set("table", exp.to_identifier(name))
    else:  # la unión añade el de abajo: se baja desde el de arriba
        for name in extra:
            chain.append(_link(table, name, exp.column(parent_key, name), high.copy()))
            high.set("table", exp.to_identifier(name))
    joins = select.args["joins"]
    place = next(i for i, node in enumerate(joins) if node is join)
    select.set("joins", [*joins[:place], *chain, *joins[place:]])
    _only_level(select, top_name, item)
    return tree.sql(dialect=dialect)


def _drop_above(
    tree: exp.Expr,
    select: exp.Select,
    chain: list[str],
    item: PlanFilter,
    above: dict[str, tuple[str, exp.Join, exp.Column, exp.Column]],
) -> bool:
    """Si el cargo se filtra en un alias de más abajo, quita los de arriba que nadie usa."""
    column = item.field.partition(".")[2]
    wanted = [exp.column(column, alias).eq(exp.Literal.string(str(item.value))) for alias in chain]
    held = [i for i, each in enumerate(wanted) if each in list(select.find_all(exp.EQ))]
    if len(held) != 1 or held[0] == len(chain) - 1:
        return False
    joins = [above[alias][1] for alias in chain[held[0] : -1]]
    extra = chain[held[0] + 1 :]
    if [join.this.alias_or_name.lower() for join in joins] != extra:
        return False
    if not all(_is_plain(join, left=True) for join in joins) or _used_outside(
        tree, set(extra), joins
    ):
        return False
    select.set("joins", [j for j in select.args["joins"] if not any(j is d for d in joins)])
    return True


def _used_outside(tree: exp.Expr, aliases: set[str], joins: list[exp.Join]) -> bool:
    """Si esos alias (o una columna sin alias, que podría ser suya) salen fuera de las uniones."""
    for node in tree.find_all(exp.Column):
        owner = node.find_ancestor(exp.Join)
        if (not node.table or node.table.lower() in aliases) and not any(
            owner is join for join in joins
        ):
            return True
    return False


def _shorten(
    tree: exp.Expr,
    select: exp.Select,
    chain: list[str],
    levels: int,
    above: dict[str, tuple[str, exp.Join, exp.Column, exp.Column]],
) -> bool:
    """Quita los niveles que sobran bajo el último alias, si nada más los usa."""
    extra = set(chain[levels - 1 : -1])
    links = [above[alias] for alias in chain[levels - 2 : -1]]
    for top, join, _, _ in links:
        if not _is_plain(join, left=True) or join.this.alias_or_name.lower() != top:
            return False
    joins = [join for _, join, _, _ in links]
    if _used_outside(tree, extra, joins):
        return False
    links[-1][2].set("table", links[0][2].args["table"].copy())
    dropped = joins[:-1]
    select.set("joins", [j for j in select.args["joins"] if not any(j is d for d in dropped)])
    return True


def _link(table: str, name: str, low: exp.Expr, high: exp.Expr, side: str = "") -> exp.Join:
    joined = exp.alias_(exp.to_table(table), name, table=True)
    return exp.Join(this=joined, on=low.eq(high), side=side or None)


def _is_plain(join: exp.Join, *, left: bool) -> bool:
    """`JOIN` o, si se acepta, `LEFT JOIN`: al subir da lo mismo, porque se filtra por el nivel."""
    return join.side in (("", "LEFT") if left else ("",)) and join.kind in ("", "INNER", "OUTER")


def _links(model: SemanticModel, low: str, high: str) -> bool:
    ends = (low.lower(), high.lower())
    return any((rel.from_.lower(), rel.to.lower()) == ends for rel in model.relationships)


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


def asked_level(model: SemanticModel, question: str) -> tuple[PlanFilter, str] | None:
    """El nivel de una jerarquía por el que la pregunta pide desglosar, y su llave."""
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


def level_missing(
    sql: str, model: SemanticModel, question: str, dialect: str
) -> tuple[PlanFilter, str] | None:
    """El nivel que pide la pregunta si el SQL ni siquiera usa su tabla, y su llave.

    Pidieron las ventas por gerente regional y la consulta las da por región.
    """
    asked = asked_level(model, question)
    if asked is None:
        return None
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    table = asked[0].field.partition(".")[0].lower()
    return None if any(n.name.lower() == table for n in tree.find_all(exp.Table)) else asked


def base_tables(sql: str, model: SemanticModel, table: str, dialect: str) -> list[str]:
    """Las tablas del SQL que se unen directamente con `table`."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return []
    used = {node.name.lower() for node in tree.find_all(exp.Table)}
    linked = [
        rel.from_.partition(".")[0]
        for rel in model.relationships
        if rel.to.partition(".")[0] == table and rel.from_.partition(".")[0] != table
    ]
    return [name for name in dict.fromkeys(linked) if name.lower() in used]
