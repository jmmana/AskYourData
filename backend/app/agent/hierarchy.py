"""Cuántos niveles separan una métrica de un nivel de la jerarquía («gerente regional»).

La IA sabe subir por `jefe_id`, pero cuenta mal los niveles, y con uno de más el resultado sale
vacío. Aquí se cuentan en la base, con consultas que pasan por el guardián y el filtro del rol.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.entities import Runner
from app.agent.sql_values import text_filters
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


def unclimbed_levels(sql: str, model: SemanticModel, dialect: str) -> list[tuple[str, PlanFilter]]:
    """Filtros de texto sobre una tabla jerárquica que el SQL une una sola vez, sin subir.

    Cada uno va con la tabla que la referencia, desde donde se cuentan los niveles.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return []
    used = [table.name for table in tree.find_all(exp.Table)]
    found: list[tuple[str, PlanFilter]] = []
    for field, value in text_filters(tree, model):
        table = field.partition(".")[0]
        bases = {
            rel.from_.partition(".")[0]
            for rel in model.relationships
            if rel.to.partition(".")[0] == table and rel.from_.partition(".")[0] in used
        } - {table}
        if used.count(table) == 1 and len(bases) == 1:
            found.append((bases.pop(), PlanFilter(field, "=", value)))
    return found
