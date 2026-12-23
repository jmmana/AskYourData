"""Columnas del SQL de la IA con el nombre de otra cosa.

`productos.nombre AS proveedor` no da un error: da una lista de productos con el título de
proveedores, y nada en la respuesta avisa que está mal.
"""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.dimensions import mentions, tokens
from app.agent.sql_values import column_field
from app.semantic.schema import SemanticModel

# Columnas que nombran la fila de su tabla: con otro título, nombran lo que no es.
_NAMES = {"nombre", "name", "descripcion", "description", "titulo", "title"}


@dataclass(frozen=True, slots=True)
class Mislabeled:
    """`field` sale con el título `alias`, que nombra a `table`; se llega a ella por `key`."""

    field: str
    alias: str
    table: str
    key: str


def mislabeled_name(sql: str, model: SemanticModel, dialect: str) -> Mislabeled | None:
    """El primer nombre de una tabla que sale como si fuera el de otra, o `None`.

    Solo cuenta si el título es el nombre de una tabla a la que apunta la de la columna
    (`productos.proveedor_id` → `proveedores`): con menos que eso, el título puede ser correcto.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    names = {t.name.lower(): t.name for t in model.tables}
    for cte in tree.find_all(exp.CTE):
        names.pop(cte.alias_or_name.lower(), None)
    for select in tree.find_all(exp.Select):
        for shown in select.expressions:
            if not isinstance(shown, exp.Alias) or not isinstance(shown.this, exp.Column):
                continue
            if shown.this.name.lower() not in _NAMES:
                continue
            field = column_field(shown.this, names, model)
            if field is None:
                continue
            title = [w for w in tokens(shown.alias.replace("_", " ")) if not w & _NAMES]
            owner = field.rpartition(".")[0]
            for relation in model.relationships:
                source = relation.from_.rpartition(".")[0]
                target = relation.to.rpartition(".")[0]
                term = target.replace("_", " ")
                if source != owner or target == owner or len(title) != len(tokens(term)):
                    continue
                if mentions(title, term):
                    return Mislabeled(
                        field, shown.alias, target, f"{relation.from_} = {relation.to}"
                    )
    return None
