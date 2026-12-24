"""Turnos fuera del historial: los paneles de un tablero y los informes por correo."""

import uuid

from sqlalchemy.orm import Session

from app.db.models import Message


def forget_result(session: Session, turn_id: str | None) -> None:
    """Quita el resultado de un turno fuera del historial; su registro de auditoría se queda."""
    message = session.get(Message, uuid.UUID(turn_id)) if turn_id else None
    if message is not None:
        message.events, message.content = None, ""
        session.commit()
