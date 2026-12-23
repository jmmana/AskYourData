"""Cuánto tiempo se guarda la auditoría (docs/SEGURIDAD.md#cuánto-tiempo-se-guarda).

Lo elige quien administra. Mientras no elija nada, se guarda todo. Los turnos y el texto enviado a
la IA tienen plazos distintos: el texto pesa mucho más y suele hacer falta menos tiempo.

Borrar un turno de la auditoría no borra la conversación.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, delete, func, null, select, update
from sqlalchemy.orm import Session

from app.db.models import AppSetting, QueryRun

logger = logging.getLogger(__name__)

SETTING_KEY = "audit_retention"
# Los presupuestos mensuales suman el costo de los turnos del mes: menos días los dejaría cortos.
MIN_AUDIT_DAYS = 31
MAX_DAYS = 3650
_BATCH = 500  # lotes cortos: SQLite admite un solo escritor y los turnos también escriben
_EVERY_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class Retention:
    """Días que se guarda cada cosa; `None` es para siempre."""

    audit_days: int | None = None
    prompts_days: int | None = None


@dataclass(frozen=True)
class Expired:
    """Cuántos turnos salen de la auditoría y a cuántos se les quita solo el texto enviado."""

    turns: int
    prompts: int


def read_retention(session: Session) -> Retention:
    found = session.get(AppSetting, SETTING_KEY)
    return Retention(**found.value) if found is not None else Retention()


def save_retention(session: Session, retention: Retention) -> None:
    found = session.get(AppSetting, SETTING_KEY)
    if found is None:
        session.add(AppSetting(key=SETTING_KEY, value=asdict(retention)))
    else:
        found.value = asdict(retention)
    session.commit()


def _expired_turns(retention: Retention, now: datetime) -> Any:
    assert retention.audit_days is not None
    return QueryRun.created_at < now - timedelta(days=retention.audit_days)


def _expired_prompts(retention: Retention, now: datetime) -> list[Any]:
    assert retention.prompts_days is not None
    old = QueryRun.created_at < now - timedelta(days=retention.prompts_days)
    conditions = [old, QueryRun.prompts.is_not(null())]
    if retention.audit_days is not None:  # los que se borran enteros se cuentan aparte
        conditions.append(QueryRun.created_at >= now - timedelta(days=retention.audit_days))
    return conditions


def count_expired(session: Session, retention: Retention, now: datetime | None = None) -> Expired:
    """Lo que se borraría hoy con esos plazos, sin borrar nada."""
    now = now or datetime.now(UTC)
    turns = prompts = 0
    count = select(func.count()).select_from(QueryRun)
    if retention.audit_days is not None:
        turns = session.scalar(count.where(_expired_turns(retention, now))) or 0
    if retention.prompts_days is not None:
        prompts = session.scalar(count.where(*_expired_prompts(retention, now))) or 0
    return Expired(turns, prompts)


def apply_retention(session: Session, now: datetime | None = None) -> Expired:
    """Borra lo que ya cumplió el plazo elegido. Sin plazo no toca nada."""
    now = now or datetime.now(UTC)
    retention = read_retention(session)
    turns = prompts = 0
    if retention.audit_days is not None:
        turns = _in_batches(
            session,
            [_expired_turns(retention, now)],
            lambda ids: delete(QueryRun).where(QueryRun.id.in_(ids)),
        )
    if retention.prompts_days is not None:
        prompts = _in_batches(
            session,
            _expired_prompts(retention, now),
            lambda ids: update(QueryRun).where(QueryRun.id.in_(ids)).values(prompts=null()),
        )
    if turns or prompts:
        logger.info("Retención de la auditoría: %s turnos y %s textos borrados", turns, prompts)
    return Expired(turns, prompts)


def _in_batches(session: Session, conditions: list[Any], change: Callable[[Any], Any]) -> int:
    total = 0
    while ids := session.scalars(select(QueryRun.id).where(*conditions).limit(_BATCH)).all():
        session.execute(change(ids), execution_options={"synchronize_session": False})
        session.commit()
        total += len(ids)
    return total


async def run_daily(engine: Engine) -> None:
    """Aplica la retención al arrancar y luego una vez al día, mientras viva la app."""

    def once() -> None:
        with Session(engine) as session:
            apply_retention(session)

    while True:
        try:
            await asyncio.to_thread(once)
        except Exception:
            logger.exception("No se pudo aplicar la retención de la auditoría")
        await asyncio.sleep(_EVERY_SECONDS)
