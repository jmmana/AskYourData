"""Preguntas por un dato oculto del modelo (docs/SEGURIDAD.md#capas-de-defensa).

La IA no ve las columnas ocultas, así que no puede consultarlas; pero a veces, en vez de decir que
no puede, responde con otro dato: pidieron la cédula y muestra el nombre o el número interno. Lo
mismo pasa con las tablas que el rol no ve: pidieron los proveedores y lista los productos.
"""

from app.agent.dimensions import mentions, tokens
from app.semantic.schema import SemanticModel


def hidden_term(question: str, model: SemanticModel) -> str | None:
    """La palabra de la pregunta que nombra una columna oculta, o `None`.

    Usa el nombre y los sinónimos de la columna. Si esa palabra también nombra algo visible (una
    tabla, otra columna o una métrica), la pregunta puede ser por eso y no se dice nada.
    """
    columns = [column for table in model.tables for column in table.columns]
    visible: list[str] = []
    for column in columns:
        if not column.hidden:
            visible += [column.name, *column.synonyms]
    for table in model.tables:
        visible += [table.name, *table.synonyms]
    for metric in model.metrics:
        visible += [metric.name, metric.label, *metric.synonyms]
    words = tokens(question)
    for column in columns:
        if not column.hidden:
            continue
        for term in (*column.synonyms, column.name):
            if mentions(words, term) and not any(mentions(tokens(v), term) for v in visible):
                return term
    return None


def hidden_table_term(question: str, model: SemanticModel, role: str | None) -> str | None:
    """La palabra de la pregunta que nombra una tabla que el rol no ve, o `None`.

    Usa el nombre y los sinónimos de la tabla. Como en `hidden_term`, no cuenta si esa palabra
    también nombra algo que el rol sí ve. Los identificadores no cuentan como visibles:
    `productos.proveedor_id` es un número interno, no el proveedor.
    """
    found = next((r for r in model.security.roles if r.name == role), None)
    if found is None or not found.hidden_tables:
        return None
    hidden = set(found.hidden_tables)
    visible: list[str] = []
    for table in model.tables:
        if table.name in hidden:
            continue
        visible += [table.name, *table.synonyms]
        for column in table.columns:
            if not column.hidden and column.role != "id":
                visible += [column.name, *column.synonyms]
    for metric in model.metrics:
        if metric.table not in hidden:
            visible += [metric.name, metric.label, *metric.synonyms]
    words = tokens(question)
    for table in model.tables:
        if table.name not in hidden:
            continue
        for term in (table.name, *table.synonyms):
            if mentions(words, term) and not any(mentions(tokens(v), term) for v in visible):
                return term
    return None
