"""Métrica ambigua según el texto de la pregunta (docs/FLUJO_CONVERSACIONAL.md#cuándo-pregunta).

Si dos métricas comparten un sinónimo («facturé» → con IVA o sin IVA) y la pregunta lo usa, la IA
suele elegir una sin decirlo. Aquí se detecta con los sinónimos del modelo semántico, sin IA: quien
administra decide qué palabras son ambiguas al declararlas en más de una métrica.
"""

from collections.abc import Sequence

from app.agent.dimensions import mentions, tokens
from app.engine.catalog import normalize
from app.semantic.schema import Metric


def _terms(metric: Metric) -> set[str]:
    return {normalize(term) for term in [metric.label, *metric.synonyms]}


def _label_words(metric: Metric) -> set[frozenset[str]]:
    return set(tokens(metric.label))


def ambiguous_metrics(
    metrics: Sequence[Metric], chosen: Metric, question: str, previous: str | None = None
) -> list[Metric]:
    """Métricas entre las que hay que preguntar, o `[]` si la pregunta no es ambigua.

    `chosen` es la métrica que propuso la IA y `previous` la del último plan. No se pregunta si la
    pregunta trae una palabra que distingue a una candidata («facturación sin IVA») ni si la
    conversación ya venía hablando de la métrica elegida.
    """
    if previous == chosen.name:
        return []
    words = tokens(question)
    own = _terms(chosen)
    candidates = [chosen]
    for metric in metrics:
        shared = own & _terms(metric)
        if metric.name != chosen.name and any(mentions(words, term) for term in shared):
            candidates.append(metric)
    if len(candidates) == 1:
        return []
    labels = [_label_words(metric) for metric in candidates]
    distinctive = {w for label in labels for w in label if not all(w in other for other in labels)}
    if any(word & token for word in words for token in distinctive):
        return []
    return candidates
