"""Filtros del plan que contradicen la definición de la métrica.

«Facturas pendientes» con `ventas_netas`, que solo cuenta `estado = 'PAGADA'`, no da un error: da un
total vacío, o uno que ignora parte de lo pedido.
"""

from collections.abc import Sequence

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.engine.catalog import PlanFilter, normalize
from app.semantic.schema import Metric


def contradiction(metric: Metric, filters: Sequence[PlanFilter]) -> str | None:
    """Qué filtro choca con la métrica, o `None`."""
    fixed: dict[str, str] = {}
    for text in metric.filters:
        try:
            node = sqlglot.parse_one(text)
        except SqlglotError:
            continue
        if isinstance(node, exp.EQ) and isinstance(node.this, exp.Column):
            value = node.expression
            if isinstance(value, exp.Literal) and value.is_string:
                fixed[f"{node.this.table or metric.table}.{node.this.name}"] = value.name
    for item in filters:
        own = fixed.get(item.field)
        if own is None or item.op not in ("=", "in"):
            continue
        wanted = item.value if isinstance(item.value, list) else [item.value]
        if any(normalize(str(value)) != normalize(own) for value in wanted):
            return (
                f"La métrica «{metric.name}» solo cuenta {item.field} = '{own}', así que no "
                f"se puede filtrar por {', '.join(str(v) for v in wanted)}. "
                "Usa una métrica que lo mida o "
                '`intent = "sql"` con el filtro pedido y sin el de la métrica'
            )
    return None
