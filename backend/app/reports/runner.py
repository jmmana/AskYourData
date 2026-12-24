"""Envía los informes programados cuando llega su hora.

Cada réplica revisa la tabla por su cuenta. Antes de enviar uno lo aparta moviendo su próxima fecha
en una sola instrucción, así que lo envía solo la que gana. Si la app estuvo apagada a la hora de un
envío, sale una vez al volver.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

from cryptography.fernet import MultiFernet
from sqlalchemy import CursorResult, Engine, select, update
from sqlalchemy.orm import Session

from app.api.dashboards import visible_dashboards
from app.db.models import Dashboard, ReportSchedule, SavedQuestion, User
from app.mail.sender import MailError, send_mail
from app.reports.panels import run_panel
from app.reports.render import render_html, render_text
from app.reports.schedule import Schedule, next_run
from app.security.crypto import get_cipher
from app.settings.env import get_settings

logger = logging.getLogger(__name__)

_EVERY_SECONDS = 30
_UNEXPECTED = "Error inesperado al preparar el informe."


def schedule_of(row: ReportSchedule) -> Schedule:
    return Schedule(row.frequency, row.day, row.hour, row.timezone)


def run_due(engine: Engine, now: datetime | None = None) -> int:
    """Envía los que ya tocan y devuelve cuántos apartó."""
    now = now or datetime.now(UTC)
    with Session(engine) as session:
        due = session.scalars(
            select(ReportSchedule.id)
            .where(ReportSchedule.next_run_at <= now)
            .order_by(ReportSchedule.next_run_at)
        ).all()
    sent = 0
    for schedule_id in due:
        try:
            sent += _run_one(engine, schedule_id, now)
        except Exception:  # que uno roto no deje sin enviar los demás
            logger.exception("Falló el informe programado %s", schedule_id)
    return sent


def _run_one(engine: Engine, schedule_id: uuid.UUID, now: datetime) -> bool:
    with Session(engine, expire_on_commit=False) as session:
        row = session.get(ReportSchedule, schedule_id)
        if row is None or not _claim(session, row, now):
            return False
        error: str | None = None
        try:
            sent = _deliver(session, row, get_cipher(), now)
        except MailError as exc:
            sent, error = True, str(exc)
        except Exception:
            session.rollback()
            logger.exception("Falló el informe programado %s", schedule_id)
            sent, error = True, _UNEXPECTED
        if not sent:
            # Dejaron de compartirlo o de dar acceso a sus fuentes: no hay nada que enviar.
            session.delete(row)
            logger.info("Informe %s quitado: su tablero ya no está disponible", schedule_id)
        else:
            row.last_error = error
            row.last_sent_at = now if error is None else row.last_sent_at
        session.commit()
        return True


def _claim(session: Session, row: ReportSchedule, now: datetime) -> bool:
    changed = session.execute(
        update(ReportSchedule)
        .where(ReportSchedule.id == row.id, ReportSchedule.next_run_at == row.next_run_at)
        .where(ReportSchedule.next_run_at <= now)
        .values(next_run_at=next_run(schedule_of(row), now)),
        execution_options={"synchronize_session": False},
    )
    session.commit()
    session.refresh(row)
    return cast(CursorResult[Any], changed).rowcount == 1


def _deliver(session: Session, row: ReportSchedule, cipher: MultiFernet, now: datetime) -> bool:
    """Prepara y envía el informe. `False` si la persona ya no puede ver el tablero."""
    user = session.get(User, row.user_id)
    dashboard = session.get(Dashboard, row.dashboard_id)
    if user is None or dashboard is None:
        return False
    if dashboard.user_id != user.id and not dashboard.shared:
        return False
    found = visible_dashboards(session, user, [dashboard])
    if not found:
        return False
    questions = [session.get(SavedQuestion, question_id) for question_id in found[0].question_ids]
    panels = [run_panel(session, user, saved, cipher) for saved in questions if saved is not None]
    if not panels:
        raise MailError("El tablero no tiene paneles")
    base = (get_settings().public_url or "").rstrip("/")
    link = f"{base}/tableros?tablero={dashboard.id}"
    today = now.astimezone(ZoneInfo(row.timezone)).strftime("%d/%m/%Y")
    send_mail(
        user.email,
        f"{dashboard.name} · {today}",
        render_text(dashboard.name, panels, link),
        render_html(dashboard.name, panels, link),
    )
    return True


async def run_scheduled(engine: Engine) -> None:
    """Revisa cada medio minuto si hay informes por enviar, mientras viva la app."""
    while True:
        try:
            await asyncio.to_thread(run_due, engine)
        except Exception:
            logger.exception("No se pudieron revisar los informes programados")
        await asyncio.sleep(_EVERY_SECONDS)
