"""Período que pide la pregunta y que el SQL de la IA no usa (docs/FLUJO_CONVERSACIONAL.md).

En la ruta del catálogo las fechas las calcula el motor. En una consulta a la medida las escribe la
IA, que a veces olvida el período o usa otro año: «en octubre» con las fechas de 2025.
"""

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from app.engine.periods import PeriodConfig, PeriodRange, resolve_period

_WORD = re.compile(r"[\w/-]+")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_NOW = re.compile(r"current_date|current_timestamp|now|getdate", re.I)
# Llevan una fecha al inicio de su año o mes: con ellas, partir de hoy sí da un período cerrado.
_START_OF = re.compile(r"start of", re.I)
_CALENDAR = re.compile(
    r"trunc|\b(?:year|month|quarter|extract|strftime|datepart|date_part|datefromparts"
    r"|eomonth|to_char|format|last_day|date_format)\s*\(",
    re.I,
)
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


def period_hint(question: str, config: PeriodConfig, now: datetime) -> str | None:
    """Las fechas exactas del período que nombra la pregunta, para que la IA no las calcule."""
    asked = asked_period(question, config, now)
    if asked is None:
        return None
    phrase, period = asked
    return (
        f"«{phrase}» va desde {period.start} (incluido) hasta {period.end_exclusive} (sin incluir)."
    )


def period_problem(question: str, sql: str, config: PeriodConfig, now: datetime) -> str | None:
    """Qué corregir si el SQL no nombra ningún año del período pedido; `None` si está bien.

    Se conforma con el año, para no rechazar formas válidas de escribir el mismo período. Una
    consulta relativa a hoy (`CURRENT_DATE`, `'now'`) tampoco se discute, salvo que el período ya
    haya terminado: restarle un año a hoy da los últimos 12 meses, no «el año pasado».
    """
    asked = asked_period(question, config, now)
    if asked is None:
        return None
    phrase, period = asked
    today = now.astimezone(ZoneInfo(config.timezone)).date()
    if today > period.end_exclusive and not _is_calendar(sql, str(today)):
        for day in (today, today + timedelta(days=1)):
            sql = sql.replace(str(day), "")  # su año no dice nada del período pedido
    elif _NOW.search(sql):
        return None
    if {str(period.start.year), str(period.end_exclusive.year)} & set(_YEAR.findall(sql)):
        return None
    return (
        f"La pregunta pide «{phrase}» y la consulta no usa ese período: va desde {period.start} "
        f"(incluido) hasta {period.end_exclusive} (sin incluir). Filtra por esas fechas y deja lo "
        "demás igual."
    )


def _is_calendar(sql: str, today: str) -> bool:
    """Si las fechas relativas a hoy se llevan al inicio de un año o de un mes."""
    if _CALENDAR.search(sql):
        return True
    # `DATE('hoy', '-1 year')` a secas empieza a mitad de año, aunque el final sí sea un inicio.
    shifted = re.search(rf"'(?:{today}|now)'\s*,\s*'-\d+ \w+'\s*\)", sql, re.I)
    return shifted is None and _START_OF.search(sql) is not None
