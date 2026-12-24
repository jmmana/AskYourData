"""Rol de las columnas que el modelo no clasifica, según su tipo y sus llaves.

Al conectar una base, el modelo automático trae los tipos y las llaves, pero no dice qué es cada
columna. Las comprobaciones del agente (textos reales, niveles, cifras) dependen de ese rol: sin
él solo funcionarían con un modelo revisado a mano.
"""

import re

from app.semantic.schema import Column, ColumnRole, SemanticModel

_TIME = re.compile(r"date|time", re.I)
_TEXT = re.compile(r"n?(?:var)?char|n?text|\w+text\b|string|citext|clob|enum|character", re.I)
_NUMBER = re.compile(
    r"(?:big|small|medium|tiny)?int(?:eger|\d+)?\b|numeric|decimal|number|float|double|real|(?:small)?money",
    re.I,
)
_ID = re.compile(r"uuid|uniqueidentifier", re.I)


def with_roles(model: SemanticModel) -> SemanticModel:
    """Copia del modelo con un rol en cada columna sin clasificar; las demás no se tocan."""
    keys = {end for rel in model.relationships for end in (rel.from_, rel.to)}
    tables = []
    for table in model.tables:
        columns = [
            column.model_copy(
                update={
                    "role": _role(
                        column,
                        column.name in table.primary_key or f"{table.name}.{column.name}" in keys,
                    )
                }
            )
            if column.role == "other"
            else column
            for column in table.columns
        ]
        tables.append(table.model_copy(update={"columns": columns}))
    return model.model_copy(update={"tables": tables})


def _role(column: Column, is_key: bool) -> ColumnRole:
    kind = column.type or ""
    if is_key or _ID.match(kind):
        return "id"
    if _TIME.match(kind):
        return "time"
    if _TEXT.match(kind):
        return "dimension"
    return "measure" if _NUMBER.match(kind) else "other"
