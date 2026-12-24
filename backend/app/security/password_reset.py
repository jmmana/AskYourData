"""Recuperar la contraseña con un enlace por correo (docs/SEGURIDAD.md#recuperar-la-contraseña).

El enlace lleva un token firmado que vence en 30 minutos. No hace falta guardarlo: incluye la
versión de sesión del usuario, que sube al cambiar la contraseña, así que sirve una sola vez.
"""

import logging
import uuid
from datetime import timedelta
from typing import Any, cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import User
from app.db.session import get_engine
from app.mail.sender import MailError, send_mail
from app.security.auth import (
    AuthError,
    LoginThrottle,
    create_token,
    decode_token,
    hash_password,
    normalize_email,
)
from app.settings.env import get_settings

logger = logging.getLogger(__name__)

RESET_TTL = timedelta(minutes=30)
# Enlaces por correo y hora: nadie puede llenarle el buzón a otra persona.
throttle = LoginThrottle(max_attempts=3, window_seconds=60 * 60)


def request_reset(session: Session, email: str) -> uuid.UUID | None:
    """El usuario al que hay que escribirle, o `None`. Quien llama responde igual en los dos casos,
    para no revelar qué correos tienen cuenta."""
    key = normalize_email(email)
    if throttle.acquire(session, f"reset:{key}"):
        return None
    return session.scalar(select(User.id).where(User.email == key))


def send_reset(user_id: uuid.UUID) -> None:
    """Escribe el correo con el enlace. Corre después de responder: así la espera del servidor de
    correo tampoco delata si la cuenta existe."""
    with sessionmaker(bind=get_engine())() as session:
        user = session.get(User, user_id)
        if user is None:
            return
        token = create_token(user.id, "reset", RESET_TTL, user.session_version)
        to = user.email
    base = (get_settings().public_url or "").rstrip("/")
    # En el fragmento: el navegador no lo envía al servidor y no queda en ningún registro.
    link = f"{base}/restablecer#{token}"
    minutes = int(RESET_TTL.total_seconds() // 60)
    text = (
        "Hola:\n\n"
        "Alguien pidió cambiar la contraseña de tu cuenta de AskYourData. Si fuiste tú, abre "
        f"este enlace antes de {minutes} minutos. Sirve una sola vez:\n\n{link}\n\n"
        "Si no fuiste tú, ignora este correo: tu contraseña sigue igual.\n"
    )
    try:
        send_mail(to, "Cambia tu contraseña de AskYourData", text)
    except MailError as exc:
        logger.error("No se pudo enviar el enlace para cambiar la contraseña: %s", exc)


def reset_password(session: Session, token: str, password: str) -> uuid.UUID:
    invalid = AuthError(400, "invalid_reset_token", "El enlace ya se usó o venció. Pide uno nuevo.")
    try:
        claims = decode_token(token, "reset")
    except AuthError as exc:
        raise invalid from exc
    # En una sola instrucción: de dos peticiones con el mismo enlace cambia la contraseña una.
    changed = session.execute(
        update(User)
        .where(User.id == claims.user_id, User.session_version == claims.version)
        .values(password_hash=hash_password(password), session_version=claims.version + 1)
    )
    session.commit()
    if cast(CursorResult[Any], changed).rowcount != 1:
        raise invalid
    return claims.user_id
