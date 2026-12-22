"""Preguntas por un dato oculto del modelo (docs/SEGURIDAD.md#capas-de-defensa).

La IA no ve las columnas ocultas, así que no puede consultarlas; pero a veces, en vez de decir que
no puede, responde con otro dato: pidieron la cédula y muestra el nombre o el número interno.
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
