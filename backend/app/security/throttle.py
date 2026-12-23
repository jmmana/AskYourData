"""Bloqueo por intentos fallidos de entrada."""

import hashlib
import time
import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import LoginAttempt

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_WINDOW_SECONDS = 15 * 60


class LoginThrottle:
    """Cuenta los intentos por correo en una ventana deslizante, en la base de la app: el límite
    es el mismo con una réplica o con varias."""

    def __init__(
        self,
        max_attempts: int = MAX_FAILED_ATTEMPTS,
        window_seconds: float = LOCKOUT_WINDOW_SECONDS,
    ) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds

    def acquire(self, session: Session, email: str) -> int:
        """Cuenta el intento ANTES de verificar la contraseña. Devuelve los segundos de espera si
        ya no quedan intentos, o 0. Un inicio de sesión correcto llama a `reset`.

        Primero guarda el intento y después cuenta: de varias peticiones en paralelo, la última en
        guardar ve todas las demás, así que nunca pasan más de `max_attempts`.
        """
        now = time.time()
        key = _email_hash(email)
        attempt = LoginAttempt(id=uuid.uuid4(), email_hash=key, at=now)
        attempt_id = attempt.id
        session.execute(delete(LoginAttempt).where(LoginAttempt.at <= now - self.window_seconds))
        session.add(attempt)
        session.commit()
        count, oldest = session.execute(
            select(func.count(), func.min(LoginAttempt.at)).where(
                LoginAttempt.email_hash == key, LoginAttempt.at > now - self.window_seconds
            )
        ).one()
        if count <= self.max_attempts:
            return 0
        # Un intento rechazado no cuenta: insistir no alarga el bloqueo.
        session.execute(delete(LoginAttempt).where(LoginAttempt.id == attempt_id))
        session.commit()
        return max(1, int(oldest + self.window_seconds - now) + 1)

    def reset(self, session: Session, email: str) -> None:
        session.execute(delete(LoginAttempt).where(LoginAttempt.email_hash == _email_hash(email)))
        session.commit()


def _email_hash(email: str) -> str:
    return hashlib.sha256(email.encode()).hexdigest()


_throttle = LoginThrottle()


def get_throttle() -> LoginThrottle:
    return _throttle
