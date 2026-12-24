"""Niveles de una jerarquía (cargos, tipos) leídos de la base cuando el modelo no los declara.

«Ventas por gerente regional» solo se entiende sabiendo que «Gerente regional» es un cargo de una
tabla que se relaciona consigo misma. Un modelo recién conectado no lo dice.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.dimensions import asks_breakdown
from app.agent.entities import SEARCH_LIMIT, Runner, sample_sql, text_column
from app.engine.catalog import PlanFilter
from app.semantic.schema import SemanticModel

MAX_COLUMNS = 6  # cada columna es una consulta


def with_levels(model: SemanticModel, question: str, run: Runner) -> SemanticModel:
    """Copia del modelo con los valores de las columnas de categorías de esas tablas."""
    recursive = {
        rel.from_.rpartition(".")[0]
        for rel in model.relationships
        if rel.from_.rpartition(".")[0] == rel.to.rpartition(".")[0]
    }
    if not recursive or not asks_breakdown(question):
        return model
    asked = 0
    tables = []
    for table in model.tables:
        columns = list(table.columns)
        declared = any(column.sample_values for column in columns)
        for i, column in enumerate(columns):
            field = f"{table.name}.{column.name}"
            if table.name not in recursive or declared or asked >= MAX_COLUMNS:
                break
            if column.hidden or text_column(model, field) is None:
                continue
            asked += 1
            values = run(sample_sql(field))
            if 0 < len(values) < SEARCH_LIMIT:
                columns[i] = column.model_copy(update={"sample_values": values})
        tables.append(table.model_copy(update={"columns": columns}))
    return model.model_copy(update={"tables": tables})


def level_not_listed(
    sql: str, model: SemanticModel, asked: tuple[PlanFilter, str], dialect: str
) -> bool:
    """Si la consulta filtra por el nivel pero no da una fila por cada registro suyo.

    Agrupar por el cargo no los separa: en ese nivel todos tienen el mismo.
    """
    table, _, level = asked[0].field.rpartition(".")
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return False
    if isinstance(tree, exp.Select) and tree.is_star and tree.find(exp.AggFunc) is None:
        return True  # los registros uno a uno, no un resultado por nivel
    for select in tree.find_all(exp.Select):
        joins = [join.this for join in select.args.get("joins") or []]
        start = select.args.get("from_") or select.args.get("from")
        sources = [node for node in (start and start.this, *joins) if isinstance(node, exp.Table)]
        own = {n.alias_or_name.lower() for n in sources if n.name.lower() == table.lower()}
        where = select.args.get("where")
        if not own or where is None or not any(e.find(exp.AggFunc) for e in select.expressions):
            continue
        held = {
            node.this.table.lower()
            for node in where.find_all(exp.EQ)
            if isinstance(node.this, exp.Column) and node.this.name.lower() == level.lower()
        } & own
        group = select.args.get("group")
        if not held or (group and any(isinstance(g, exp.Literal) for g in group.expressions)):
            continue
        listed = [c for g in (group.expressions if group else []) for c in g.find_all(exp.Column)]
        if not any(
            c.name.lower() != level.lower() and (not c.table or c.table.lower() in own)
            for c in listed
        ):
            return True
    return False


def level_reason(item: PlanFilter, parent: str, path: str | None) -> str:
    joins = (
        f"Une así, sin más niveles: {path}. El último alias es ese nivel"
        if path is not None
        else f"Sube uniendo la tabla consigo misma por {parent}, una unión por nivel"
    )
    return (
        f"«{item.value}» no es un filtro: la pregunta pide el desglose, una fila por cada registro "
        f"con {item.field} = '{item.value}'. {joins}: filtra ahí por ese valor. "
        f"Agrupa por el nombre de cada registro de ese nivel, no por {item.field}: "
        "ahí todos valen lo mismo"
    )
