"""Recibir un tablero por correo cada cierto tiempo (docs/API.md#informes-por-correo).

Cada persona programa los suyos y solo a su propio correo: así nadie recibe datos que no podría ver.
"""

import uuid
from datetime import UTC, datetime
from typing import Annotated, Self
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.api.dashboards import visible_dashboards
from app.api.errors import ApiError
from app.db.models import Dashboard, ReportSchedule, User
from app.db.session import get_session
from app.mail.sender import mail_enabled
from app.reports.schedule import Frequency, Schedule, next_run
from app.security.auth import get_current_user

router = APIRouter(prefix="/dashboards/{dashboard_id}/schedule", tags=["tableros"])

SessionDep = Annotated[Session, Depends(get_session)]
UserDep = Annotated[User, Depends(get_current_user)]


class ScheduleIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frequency: Frequency
    day: int = Field(
        default=0,
        ge=0,
        le=31,
        description="`weekly`: de 0 (lunes) a 6. `monthly`: de 1 a 31, o el último día del mes si "
        "no lo tiene. `daily`: se ignora",
    )
    hour: int = Field(ge=0, le=23)
    timezone: str = Field(max_length=64, description="Zona IANA, por ejemplo `America/Bogota`")

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError("zona horaria desconocida") from exc
        return value

    @model_validator(mode="after")
    def _day_in_range(self) -> Self:
        if self.frequency == "weekly" and self.day > 6:
            raise ValueError("weekly: day va de 0 a 6")
        if self.frequency == "monthly" and self.day < 1:
            raise ValueError("monthly: day va de 1 a 31")
        return self


class ScheduleOut(BaseModel):
    frequency: Frequency
    day: int
    hour: int
    timezone: str
    next_run_at: datetime
    last_sent_at: datetime | None
    last_error: str | None = Field(description="Por qué no salió el último, o `null` si salió")


class ScheduleStatus(BaseModel):
    enabled: bool = Field(description="Este servidor envía correos")
    email: str = Field(description="A dónde llega: el correo de quien consulta")
    schedule: ScheduleOut | None


def _status(user: User, row: ReportSchedule | None) -> ScheduleStatus:
    out = ScheduleOut.model_validate(row, from_attributes=True) if row is not None else None
    return ScheduleStatus(enabled=mail_enabled(), email=user.email, schedule=out)


def _check_visible(session: Session, user: User, dashboard_id: uuid.UUID) -> None:
    found = session.scalar(
        select(Dashboard).where(
            Dashboard.id == dashboard_id, or_(Dashboard.user_id == user.id, Dashboard.shared)
        )
    )
    if found is None or not visible_dashboards(session, user, [found]):
        raise ApiError(404, "dashboard_not_found", "El tablero no existe")


def _find(session: Session, user: User, dashboard_id: uuid.UUID) -> ReportSchedule | None:
    return session.scalar(
        select(ReportSchedule).where(
            ReportSchedule.user_id == user.id, ReportSchedule.dashboard_id == dashboard_id
        )
    )


def _check_mail() -> None:
    if not mail_enabled():
        raise ApiError(409, "mail_not_configured", "Este servidor no envía correos")


@router.get("", summary="Cuándo recibe este tablero por correo quien consulta")
def get_schedule(dashboard_id: uuid.UUID, session: SessionDep, user: UserDep) -> ScheduleStatus:
    _check_visible(session, user, dashboard_id)
    return _status(user, _find(session, user, dashboard_id))


@router.put("", summary="Programa el envío, o cambia el que había")
def put_schedule(
    dashboard_id: uuid.UUID, body: ScheduleIn, session: SessionDep, user: UserDep
) -> ScheduleStatus:
    _check_mail()
    _check_visible(session, user, dashboard_id)
    row = _find(session, user, dashboard_id)
    if row is None:
        row = ReportSchedule(user_id=user.id, dashboard_id=dashboard_id)
        session.add(row)
    row.frequency, row.day = body.frequency, body.day
    row.hour, row.timezone = body.hour, body.timezone
    plan = Schedule(body.frequency, body.day, body.hour, body.timezone)
    row.next_run_at = next_run(plan, datetime.now(UTC))
    session.commit()
    return _status(user, row)


@router.post("/send", status_code=202, summary="Envía ya el informe programado, además del próximo")
def send_now(dashboard_id: uuid.UUID, session: SessionDep, user: UserDep) -> Response:
    """Sale en la siguiente revisión, en menos de un minuto. Pedirlo varias veces envía uno."""
    _check_mail()
    row = _find(session, user, dashboard_id)
    if row is None:
        raise ApiError(404, "schedule_not_found", "Este tablero no está programado")
    row.next_run_at = datetime.now(UTC)
    session.commit()
    return Response(status_code=202)


@router.delete("", status_code=204, summary="Deja de recibirlo")
def delete_schedule(dashboard_id: uuid.UUID, session: SessionDep, user: UserDep) -> Response:
    row = _find(session, user, dashboard_id)
    if row is not None:
        session.delete(row)
        session.commit()
    return Response(status_code=204)
