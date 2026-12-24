"""Cuándo toca el siguiente envío de un informe."""

import calendar
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

Frequency = Literal["daily", "weekly", "monthly"]


@dataclass(frozen=True)
class Schedule:
    frequency: str
    day: int
    hour: int
    timezone: str


def next_run(schedule: Schedule, after: datetime) -> datetime:
    """El primer envío posterior a `after`, en UTC. La hora es la del reloj de la persona, también
    cuando cambia el horario de verano."""
    zone = ZoneInfo(schedule.timezone)
    day = after.astimezone(zone).date()
    while True:
        if _matches(schedule, day):
            # Por UTC: una hora que ese día no existe pasa a la siguiente que sí.
            found = datetime.combine(day, time(schedule.hour), zone).astimezone(UTC)
            if found > after:
                return found
        day += timedelta(days=1)


def _matches(schedule: Schedule, day: date) -> bool:
    if schedule.frequency == "weekly":
        return day.weekday() == schedule.day
    if schedule.frequency == "monthly":
        return day.day == min(schedule.day, calendar.monthrange(day.year, day.month)[1])
    return True
