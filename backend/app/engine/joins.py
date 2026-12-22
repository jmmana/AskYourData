"""Uniones que dan cifras falsas: sin condición real (`ON 1 = 1`) o que repiten lo que se suma.

No es una regla de seguridad (esas son de sqlguardllm, ADR 0003) sino de exactitud: un producto
cartesiano multiplica las filas y da una cifra falsa con apariencia de respuesta. Pasó con un
modelo real: sin acceso a los pagos, cruzó los medios de pago con el inventario y lo llamó recaudo.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.semantic.schema import SemanticModel, Table

_COMPARISONS = (exp.EQ, exp.NullSafeEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between, exp.Like)


def unrelated_sources(sql: str, model: SemanticModel, dialect: str) -> tuple[str, ...]:
    """Tablas (o alias) que alguna consulta de `sql` cruza sin relacionarlas; vacía si no hay."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return ()  # el guardián ya decide sobre el SQL que no se puede leer
    columns = {t.name.lower(): {c.name.lower() for c in t.columns} for t in model.tables}
    single_row = {
        cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if _is_single_row(cte.this)
    }
    for select in tree.find_all(exp.Select):
        if found := _unrelated(select, columns, single_row):
            return found
    return ()


def _unrelated(
    select: exp.Select, columns: dict[str, set[str]], single_row: set[str]
) -> tuple[str, ...]:
    from_ = select.args.get("from_") or select.args.get("from")
    joins: list[exp.Join] = select.args.get("joins") or []
    if from_ is None or not joins:
        return ()

    sources = [from_.this, *(join.this for join in joins)]
    names = [source.alias_or_name.lower() for source in sources]
    group = {name: name for name in names}

    def root(name: str) -> str:
        while group[name] != name:
            name = group[name]
        return name

    def connect(related: set[str]) -> None:
        first, *rest = sorted(related)
        for other in rest:
            group[root(other)] = root(first)

    # Columnas de cada tabla del modelo, para resolver las que vienen sin calificar.
    known = {
        name: columns.get(source.name.lower()) if isinstance(source, exp.Table) else None
        for name, source in zip(names, sources, strict=True)
    }
    conditions = [select.args.get("where")]
    for i, join in enumerate(joins):
        conditions.append(join.args.get("on"))
        if join.args.get("using") or join.method == "NATURAL":
            connect({names[i], names[i + 1]})

    for condition in conditions:
        if condition is None:
            continue
        for node in condition.walk(prune=lambda n: isinstance(n, exp.Subquery | exp.Select)):
            if not isinstance(node, _COMPARISONS):
                continue
            related: set[str] = set()
            for column in node.find_all(exp.Column):
                if column.table:
                    owners = {column.table.lower()} & group.keys()
                else:
                    # Sin calificar: puede ser de cualquier origen que la tenga o que no se conoce.
                    field = column.name.lower()
                    owners = {n for n, cols in known.items() if cols is None or field in cols}
                related |= owners
            if len(related) > 1:
                connect(related)

    # Cruzar con una sola fila (un total, por ejemplo) no multiplica nada; y las funciones de
    # tabla o LATERAL se relacionan por sus argumentos, no por una condición.
    relevant = [
        name
        for name, source in zip(names, sources, strict=True)
        if (isinstance(source, exp.Table) and _has_many_rows(source, single_row))
        or (isinstance(source, exp.Subquery) and not _is_single_row(source.this))
    ]
    if len({root(name) for name in relevant}) <= 1:
        return ()
    return tuple(relevant)


def _has_many_rows(source: exp.Table, single_row: set[str]) -> bool:
    """Si es una tabla de verdad o un CTE de varias filas."""
    return isinstance(source.this, exp.Identifier) and source.name.lower() not in single_row


def _is_single_row(query: exp.Expression) -> bool:
    if not isinstance(query, exp.Select):
        return False
    limit = query.args.get("limit")
    if isinstance(limit, exp.Limit) and limit.expression.name == "1":
        return True
    if query.args.get("from_") is None and query.args.get("from") is None:
        return True
    if query.args.get("group") or query.find(exp.Window) is not None:
        return False
    # Al menos un agregado, y lo demás constante: `SELECT 1 FROM t` devuelve una fila por registro.
    aggregated = [item.find(exp.AggFunc) is not None for item in query.expressions]
    return any(aggregated) and all(
        has_aggregate or item.find(exp.Column, exp.Star) is None
        for has_aggregate, item in zip(aggregated, query.expressions, strict=True)
    )


@dataclass(frozen=True, slots=True)
class RepeatedMeasure:
    """`table.column` se suma o cuenta una vez por cada fila de `by`, no una vez por registro."""

    table: str
    column: str
    by: str


def repeated_measure(sql: str, model: SemanticModel, dialect: str) -> RepeatedMeasure | None:
    """Primera suma o conteo inflado por una unión de uno a muchos, o `None`.

    `SUM(f.total)` con `factura_detalle` unida suma cada factura tantas veces como líneas tiene.
    Solo usa las relaciones declaradas en el modelo; ante la duda no dice nada.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    tables = {t.name.lower(): t for t in model.tables}
    relations = {(r.from_.lower(), r.to.lower()) for r in model.relationships}
    # Un CTE con nombre de tabla no es la tabla.
    for cte in tree.find_all(exp.CTE):
        tables.pop(cte.alias_or_name.lower(), None)
    for select in tree.find_all(exp.Select):
        if found := _repeated(select, tables, relations):
            return found
    return None


def _repeated(
    select: exp.Select, tables: dict[str, Table], relations: set[tuple[str, str]]
) -> RepeatedMeasure | None:
    from_ = select.args.get("from_") or select.args.get("from")
    joins: list[exp.Join] = select.args.get("joins") or []
    if from_ is None or not joins:
        return None
    sources = {
        source.alias_or_name.lower(): tables[source.name.lower()]
        for source in (from_.this, *(join.this for join in joins))
        if isinstance(source, exp.Table) and source.name.lower() in tables
    }

    def owner(column: exp.Column) -> str | None:
        if column.table:
            alias = column.table.lower()
            return alias if alias in sources else None
        name = column.name.lower()
        found = [a for a, t in sources.items() if any(c.name.lower() == name for c in t.columns)]
        # Con una subconsulta de por medio, una columna sin calificar podría ser suya.
        return found[0] if len(found) == 1 and len(sources) == len(joins) + 1 else None

    # Aristas de cada alias: vecino → si pasar a él repite filas (va de «uno» a «muchos»).
    edges: dict[str, dict[str, bool]] = {alias: {} for alias in sources}
    where = select.args.get("where")
    conditions = [
        node
        for condition in (where, *(join.args.get("on") for join in joins))
        for node in _walk(condition)
    ]
    # Columnas fijadas a un valor (`t.mes = '2026-10-01'`): cuentan para saber si la clave es única.
    fixed = {
        (owner(column), column.name.lower())
        for node in conditions
        if isinstance(node, exp.EQ)
        for column, value in ((node.left, node.right), (node.right, node.left))
        if isinstance(column, exp.Column) and value.find(exp.Column) is None
    }
    for node in conditions:
        if not (
            isinstance(node, exp.EQ)
            and isinstance(node.left, exp.Column)
            and isinstance(node.right, exp.Column)
        ):
            continue
        for many, one in ((node.left, node.right), (node.right, node.left)):
            many_alias, one_alias = owner(many), owner(one)
            if many_alias is None or one_alias is None or many_alias == one_alias:
                continue
            table = sources[many_alias]
            pair = (
                f"{table.name}.{many.name}".lower(),
                f"{sources[one_alias].name}.{one.name}".lower(),
            )
            if pair in relations:
                key = {k.lower() for k in table.primary_key} - {many.name.lower()}
                one_to_one = bool(table.primary_key) and all(
                    (many_alias, column) in fixed for column in key
                )
                edges[many_alias].setdefault(one_alias, False)
                edges[one_alias][many_alias] = not one_to_one

    # `LEFT JOIN d … WHERE d.id IS NULL` busca lo que no tiene filas en `d`: no repite nada.
    absent = {
        owner(node.this)
        for node in _walk(where)
        if isinstance(node, exp.Is)
        and isinstance(node.this, exp.Column)
        and isinstance(node.expression, exp.Null)
        and not isinstance(node.parent, exp.Not)
    }

    def repeaters(alias: str, seen: frozenset[str]) -> set[str]:
        found: set[str] = set()
        for other, repeats in edges[alias].items():
            if other in seen or other in absent:
                continue
            if repeats:
                found.add(other)
            found |= repeaters(other, seen | {other})
        return found

    for clause in (*select.expressions, select.args.get("having"), select.args.get("order")):
        for node in _walk(clause):
            if not isinstance(node, exp.Sum | exp.Count) or isinstance(node.this, exp.Distinct):
                continue
            columns = list(_value_columns(node.this))
            owners = [owner(column) for column in columns]
            known = [alias for alias in owners if alias is not None]
            if not columns or len(known) != len(owners):
                continue
            # Si una columna es de la tabla detallada (`d.cantidad * p.costo`), nada se repite.
            common = set.intersection(*(repeaters(a, frozenset({a})) for a in known))
            if common:
                return RepeatedMeasure(
                    sources[known[0]].name, columns[0].name, sources[min(common)].name
                )
    return None


def _walk(node: exp.Expr | None) -> Iterator[exp.Expr]:
    """Nodos de `node` sin entrar en sus subconsultas."""
    if node is not None:
        yield from node.walk(prune=lambda n: isinstance(n, exp.Subquery | exp.Select))


def _value_columns(node: exp.Expr) -> Iterator[exp.Column]:
    """Columnas cuyo valor se agrega: en `CASE WHEN a = 1 THEN b END` es `b`, no `a`."""
    if isinstance(node, exp.Column):
        yield node
    elif isinstance(node, exp.Case):
        for branch in node.args.get("ifs") or []:
            yield from _value_columns(branch.args["true"])
        if default := node.args.get("default"):
            yield from _value_columns(default)
    else:
        for child in node.iter_expressions():
            yield from _value_columns(child)


@dataclass(frozen=True, slots=True)
class MismatchedKeys:
    """Una unión que iguala identificadores de cosas distintas (un producto con una categoría)."""

    left: str
    right: str


def mismatched_keys(sql: str, model: SemanticModel, dialect: str) -> MismatchedKeys | None:
    """Primera igualdad entre claves que el modelo relaciona con cosas distintas, o `None`.

    `d.producto_id = c.categoria_id` une por casualidad de números y da cifras falsas. Dos claves
    son de lo mismo si las relaciones declaradas las conectan. Solo habla de columnas que están en
    alguna relación: de las demás no se sabe nada.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    group: dict[str, str] = {}

    def root(name: str) -> str:
        while group[name] != name:
            name = group[name]
        return name

    for relation in model.relationships:
        pair = relation.from_.lower(), relation.to.lower()
        for name in pair:
            group.setdefault(name, name)
        group[root(pair[0])] = root(pair[1])

    tables = {t.name.lower() for t in model.tables}
    tables -= {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for select in tree.find_all(exp.Select):
        from_ = select.args.get("from_") or select.args.get("from")
        joins: list[exp.Join] = select.args.get("joins") or []
        sources = {
            source.alias_or_name.lower(): source.name.lower()
            for source in (item.this for item in (from_, *joins) if item is not None)
            if isinstance(source, exp.Table) and source.name.lower() in tables
        }
        for condition in (select.args.get("where"), *(join.args.get("on") for join in joins)):
            for node in _walk(condition):
                if not isinstance(node, exp.EQ):
                    continue
                keys = [
                    f"{sources[side.table.lower()]}.{side.name.lower()}"
                    for side in (node.left, node.right)
                    if isinstance(side, exp.Column) and side.table.lower() in sources
                ]
                if len(keys) < 2 or any(key not in group for key in keys):
                    continue
                if root(keys[0]) != root(keys[1]):
                    return MismatchedKeys(*keys)
    return None
