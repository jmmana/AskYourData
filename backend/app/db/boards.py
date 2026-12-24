"""Modelos de lo que se vuelve a ver: preguntas guardadas, tableros y sus envíos por correo."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    false,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UtcDateTime
from app.db.base import now_utc as _now


class SavedQuestion(Base):
    """Pregunta ya respondida que su dueño puede volver a ejecutar sin IA. Guarda el plan, nunca
    datos: los permisos se aplican de nuevo en cada ejecución."""

    __tablename__ = "saved_question"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("user.id", ondelete="CASCADE"), index=True
    )
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255))
    plan: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


class Dashboard(Base):
    """Preguntas guardadas que se ven juntas. No guarda resultados. Compartido, lo ven también los
    demás usuarios, pero cada panel se ejecuta con los permisos de quien lo abre."""

    __tablename__ = "dashboard"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("user.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255))
    shared: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


class DashboardItem(Base):
    """Un panel: al borrar la pregunta guardada, sale de los tableros."""

    __tablename__ = "dashboard_item"

    dashboard_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("dashboard.id", ondelete="CASCADE"), primary_key=True
    )
    saved_question_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("saved_question.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    position: Mapped[int] = mapped_column(Integer)


class ReportSchedule(Base):
    """Un tablero que una persona recibe en su correo cada cierto tiempo, con sus permisos."""

    __tablename__ = "report_schedule"
    __table_args__ = (UniqueConstraint("user_id", "dashboard_id"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete="CASCADE"))
    dashboard_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("dashboard.id", ondelete="CASCADE"), index=True
    )
    frequency: Mapped[str] = mapped_column(String(16))  # daily, weekly o monthly
    # weekly: 0 (lunes) a 6; monthly: 1 a 31, o el último del mes si no lo tiene; daily: no se usa.
    day: Mapped[int] = mapped_column(Integer)
    hour: Mapped[int] = mapped_column(Integer)
    timezone: Mapped[str] = mapped_column(String(64))
    next_run_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    last_sent_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
