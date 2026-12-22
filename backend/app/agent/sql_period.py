"""Período que pide la pregunta y que el SQL de la IA no usa (docs/FLUJO_CONVERSACIONAL.md).

En la ruta del catálogo las fechas las calcula el motor. En una consulta a la medida las escribe la
IA, que a veces olvida el período o usa otro año: «en octubre» con las fechas de 2025.
"""

import re
from datetime import datetime

from app.engine.periods import PeriodConfig, PeriodRange, resolve_period

_WORD = re.compile(r"[\w/-]+")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_MAX_WORDS = 7
# Un año suelto puede ser una cantidad («más de 2000 unidades») y «hoy» acompaña a preguntas sin
# fecha («¿cuántos productos hay hoy?»): no bastan para rechazar una consulta.
_MIN_DAYS = 7


def asked_period(
    question: str, config: PeriodConfig, now: datetime
) -> tuple[str, PeriodRange] | None:
    """El único período que nombra la pregunta; `None` si no hay o si nombra varios."""
    words = [m.group() for m in _WORD.finditer(question)]
    found: list[tuple[str, PeriodRange]] = []
    start = 0
    while start < len(words):
        for size in range(min(_MAX_WORDS, len(words) - start), 0, -1):
            phrase = " ".join(words[start : start + size])
            if not phrase.isdigit() and (period := resolve_period(phrase, config, now)):
                # «mes pasado en» y «mes pasado» son lo mismo: se cita la forma corta.
                while size > 1:
                    shorter = " ".join(words[start : start + size - 1])
                    if resolve_period(shorter, config, now) != period:
                        break
                    phrase, size = shorter, size - 1
                found.append((phrase, period))
                start += size
                break
        else:
            start += 1
    if len(found) != 1:
        return None
    phrase, period = found[0]
    return (phrase, period) if (period.end_exclusive - period.start).days >= _MIN_DAYS else None


def period_problem(question: str, sql: str, config: PeriodConfig, now: datetime) -> str | None:
    """Qué corregir si el SQL no nombra ningún año del período pedido; `None` si está bien.

    Se conforma con el año, para no rechazar formas válidas de escribir el mismo período. Una
    consulta relativa a hoy (`CURRENT_DATE`, `'now'`) tampoco se discute.
    """
    asked = asked_period(question, config, now)
    if asked is None or re.search(r"current_date|current_timestamp|now|getdate", sql, re.I):
        return None
    phrase, period = asked
    if {str(period.start.year), str(period.end_exclusive.year)} & set(_YEAR.findall(sql)):
        return None
    return (
        f"La pregunta pide «{phrase}» y la consulta no usa ese período: va desde {period.start} "
        f"(incluido) hasta {period.end_exclusive} (sin incluir). Filtra por esas fechas y deja lo "
        "demás igual."
    )
