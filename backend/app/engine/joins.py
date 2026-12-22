"""Detecta uniones sin condición real entre las tablas (`JOIN b ON 1 = 1`, `FROM a, b`).

No es una regla de seguridad (esas son de sqlguardllm, ADR 0003) sino de exactitud: un producto
cartesiano multiplica las filas y da una cifra falsa con apariencia de respuesta. Pasó con un
modelo real: sin acceso a los pagos, cruzó los medios de pago con el inventario y lo llamó recaudo.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.semantic.schema import SemanticModel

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
