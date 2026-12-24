"""Cuándo toca el siguiente envío."""

from datetime import UTC, datetime

import pytest

from app.reports.schedule import Schedule, next_run

BOGOTA, MADRID = "America/Bogota", "Europe/Madrid"


@pytest.mark.parametrize(
    ("schedule", "after", "expected"),
    [
        # Hoy, si la hora no ha pasado; si ya es esa hora, mañana.
        (Schedule("daily", 0, 8, BOGOTA), "2026-12-23T12:59", "2026-12-23T13:00"),
        (Schedule("daily", 0, 8, BOGOTA), "2026-12-23T13:00", "2026-12-24T13:00"),
        # En UTC ya es jueves; en Bogotá sigue siendo miércoles.
        (Schedule("weekly", 2, 22, BOGOTA), "2026-12-24T02:00", "2026-12-24T03:00"),
        (Schedule("weekly", 0, 8, BOGOTA), "2026-12-23T12:00", "2026-12-28T13:00"),
        # El 31 es el último día en los meses más cortos.
        (Schedule("monthly", 31, 8, BOGOTA), "2027-02-01T00:00", "2027-02-28T13:00"),
        (Schedule("monthly", 1, 8, BOGOTA), "2026-12-23T00:00", "2027-01-01T13:00"),
        # Las 8 siguen siendo las 8 al cambiar la hora.
        (Schedule("daily", 0, 8, MADRID), "2027-03-27T12:00", "2027-03-28T06:00"),
        # Las 2 de ese día no existen: sale a las 3.
        (Schedule("daily", 0, 2, MADRID), "2027-03-27T12:00", "2027-03-28T01:00"),
    ],
)
def test_siguiente_envio(schedule: Schedule, after: str, expected: str) -> None:
    now = datetime.fromisoformat(after).replace(tzinfo=UTC)
    assert next_run(schedule, now) == datetime.fromisoformat(expected).replace(tzinfo=UTC)
