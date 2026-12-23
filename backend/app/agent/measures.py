"""Preguntas por una cifra que ninguna métrica mide.

«Existencias por categoría» no tiene métrica, y la IA elige la más parecida («Salidas de
inventario»): pregunta por un período que no hace falta y, si se lo dan, responde con otra cifra.
"""

from app.agent.dimensions import mentions, tokens
from app.semantic.schema import Metric, SemanticModel


def unmeasured_column(
    question: str, metric: Metric, model: SemanticModel, role: str | None
) -> tuple[str, str] | None:
    """La palabra de la pregunta y la columna de medida que nombra, si `metric` no es eso.

    Solo con certeza: la pregunta no nombra la métrica, la palabra es de una sola tabla (distinta
    de la suya, y que el rol ve) y no aparece en el nombre ni en los sinónimos de ninguna métrica.
    """
    words = tokens(question)
    named = [metric.name.replace("_", " "), metric.label, *metric.synonyms]
    if any(mentions(words, term) for term in named):
        return None
    found_role = next((r for r in model.security.roles if r.name == role), None)
    hidden = set(found_role.hidden_tables) if found_role else set()
    measured = [
        tokens(text.replace("_", " "))
        for m in model.metrics
        for text in (m.name, m.label, *m.synonyms)
    ]
    found: dict[str, str] = {}
    for table in model.tables:
        for column in table.columns:
            if column.role != "measure" or column.hidden:
                continue
            for term in (column.name.replace("_", " "), *column.synonyms):
                if mentions(words, term) and not any(mentions(text, term) for text in measured):
                    if table.name == metric.table or table.name in hidden:
                        return None
                    found.setdefault(f"{table.name}.{column.name}", term)
    if len(found) != 1:
        return None
    field, term = next(iter(found.items()))
    return term, field
