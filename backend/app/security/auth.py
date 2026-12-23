"""Autenticación: hash Argon2, JWT de usuario, bloqueo por intentos y dependencias de acceso."""

import hashlib
import logging
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, Request
from pydantic import Field
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import LoginAttempt, RevokedSession, User
from app.db.session import get_session
from app.security.crypto import jwt_signing_key

logger = logging.getLogger(__name__)

ALGORITHM = "HS256"
ACCESS_TTL = timedelta(minutes=15)
REFRESH_TTL = timedelta(days=7)
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_WINDOW_SECONDS = 15 * 60

Password = Annotated[str, Field(min_length=8, max_length=256)]

_hasher = PasswordHasher()
# Hash de relleno: se verifica cuando el correo no existe para no revelarlo por tiempo de respuesta.
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(16))


class AuthError(Exception):
    """Error de autenticación o autorización con la forma de error de la API."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def normalize_email(email: str) -> str:
    return email.strip().lower()


# --- Llave de firma ---------------------------------------------------------------------------


def get_secret_key() -> str:
    """Llave de firma de los JWT: derivada con HKDF de `ASKYOURDATA_SECRET_KEY` y distinta de la
    que cifra credenciales (`crypto.jwt_signing_key`). Sin llave en desarrollo se usa una temporal y
    en producción el arranque falla."""
    return jwt_signing_key()


# --- Tokens -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenClaims:
    user_id: uuid.UUID
    session_id: str
    version: int


def new_session_id() -> str:
    return uuid.uuid4().hex


def _encode(
    user_id: uuid.UUID, kind: str, ttl: timedelta, session_id: str | None, version: int
) -> str:
    now = datetime.now(UTC)
    claims: dict[str, Any] = {
        "sub": str(user_id),
        "typ": kind,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
        # Igual en todos los tokens de un mismo inicio de sesión: es lo que se anula al cerrarla.
        "sid": session_id or new_session_id(),
        "ver": version,
    }
    return jwt.encode(claims, get_secret_key(), algorithm=ALGORITHM)


def create_access_token(user_id: uuid.UUID, session_id: str | None = None, version: int = 0) -> str:
    return _encode(user_id, "access", ACCESS_TTL, session_id, version)


def create_refresh_token(
    user_id: uuid.UUID, session_id: str | None = None, version: int = 0
) -> str:
    return _encode(user_id, "refresh", REFRESH_TTL, session_id, version)


def decode_token(token: str, kind: str) -> TokenClaims:
    """Valida firma, expiración y tipo. No mira si la sesión se cerró: eso es `user_from_token`."""
    try:
        claims = jwt.decode(
            token, get_secret_key(), algorithms=[ALGORITHM], options={"require": ["exp", "sub"]}
        )
        if claims.get("typ") != kind:
            raise jwt.InvalidTokenError("tipo de token incorrecto")
        # Los tokens anteriores a `sid` usan su `jti`: así también se pueden anular.
        session_id = str(claims.get("sid") or claims.get("jti") or "")
        version = int(claims.get("ver", 0))  # los anteriores a `ver` son de la primera
        return TokenClaims(uuid.UUID(str(claims["sub"])), session_id, version)
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        raise AuthError(401, "invalid_token", "Credencial inválida o expirada.") from exc


def user_from_token(session: Session, token: str, kind: str) -> tuple[User, str]:
    """Usuario y sesión de un token vigente cuya sesión no se ha cerrado."""
    claims = decode_token(token, kind)
    user = session.get(User, claims.user_id)
    if (
        user is None
        or claims.version != user.session_version
        or session.get(RevokedSession, claims.session_id) is not None
    ):
        raise AuthError(401, "invalid_token", "Credencial inválida o expirada.")
    return user, claims.session_id


def revoke_session(session: Session, refresh_token: str) -> None:
    """Anula los tokens de la sesión de `refresh_token`; las demás del usuario siguen abiertas."""
    try:
        session_id = decode_token(refresh_token, "refresh").session_id
    except AuthError:
        return  # vencido o inválido: no hay nada que anular
    now = time.time()
    session.execute(delete(RevokedSession).where(RevokedSession.expires_at <= now))
    # Un día de margen por si una renovación simultánea emitió un token un instante después.
    expires_at = now + (REFRESH_TTL + timedelta(days=1)).total_seconds()
    session.add(RevokedSession(session_id=session_id, expires_at=expires_at))
    try:
        session.commit()
    except IntegrityError:  # ya estaba cerrada
        session.rollback()


# --- Bloqueo por intentos fallidos ------------------------------------------------------------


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


# --- Inicio de sesión -------------------------------------------------------------------------


@dataclass(frozen=True)
class LoginResult:
    user: User
    access_token: str
    refresh_token: str


def authenticate(session: Session, throttle: LoginThrottle, email: str, password: str) -> User:
    key = normalize_email(email)
    wait = throttle.acquire(session, key)
    if wait:
        raise AuthError(
            429, "too_many_attempts", f"Demasiados intentos fallidos. Reintenta en {wait} s."
        )
    user = session.scalar(select(User).where(User.email == key))
    # Siempre se verifica un hash, exista o no el usuario.
    valid = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not valid:  # el intento ya quedó contado en `acquire`
        raise AuthError(401, "invalid_credentials", "Correo o contraseña incorrectos.")
    throttle.reset(session, key)
    return user


def login(session: Session, throttle: LoginThrottle, email: str, password: str) -> LoginResult:
    return open_session(authenticate(session, throttle, email, password))


def open_session(user: User) -> LoginResult:
    """Sesión nueva para un usuario cuya identidad ya se comprobó."""
    sid, version = new_session_id(), user.session_version
    return LoginResult(
        user,
        create_access_token(user.id, sid, version),
        create_refresh_token(user.id, sid, version),
    )


def set_password(user: User, password: str) -> None:
    """Pone la contraseña y cierra las sesiones abiertas del usuario. Falta el `commit`."""
    user.password_hash = hash_password(password)
    user.session_version = (user.session_version or 0) + 1


def change_password(
    session: Session, throttle: LoginThrottle, user: User, current: str, new: str
) -> LoginResult:
    """Cambia la contraseña propia y abre una sesión nueva para quien la cambió. Pedir la actual
    cuenta como un intento de entrada: una sesión robada no sirve para adivinarla."""
    try:
        user = authenticate(session, throttle, user.email, current)
    except AuthError as exc:
        if exc.status_code != 401:
            raise
        # Un 401 haría que la interfaz diera la sesión por cerrada.
        raise AuthError(403, "wrong_password", "La contraseña actual no es correcta.") from exc
    set_password(user, new)
    session.commit()
    return open_session(user)


# --- Administrador inicial --------------------------------------------------------------------


def ensure_initial_admin(session: Session) -> User | None:
    """Crea el administrador inicial si no hay ninguno.

    Usa `ASKYOURDATA_ADMIN_EMAIL` y `ASKYOURDATA_ADMIN_PASSWORD`.
    """
    email = os.environ.get("ASKYOURDATA_ADMIN_EMAIL")
    password = os.environ.get("ASKYOURDATA_ADMIN_PASSWORD")
    if not email or not password:
        if session.scalar(select(User).limit(1)) is None:
            logger.warning(
                "No hay usuarios y faltan ASKYOURDATA_ADMIN_EMAIL o ASKYOURDATA_ADMIN_PASSWORD: "
                "nadie podrá iniciar sesión. Defínelas y reinicia para crear el administrador "
                "inicial."
            )
        return None
    if session.scalar(select(User).where(User.is_admin.is_(True)).limit(1)) is not None:
        return None
    key = normalize_email(email)
    if session.scalar(select(User).where(User.email == key)) is not None:
        return None
    admin = User(email=key, password_hash=hash_password(password), is_admin=True)
    session.add(admin)
    session.commit()
    logger.info("Administrador inicial creado: %s", key)
    return admin


# --- Dependencias de acceso -------------------------------------------------------------------


def get_current_user(request: Request, session: Annotated[Session, Depends(get_session)]) -> User:
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthError(401, "not_authenticated", "Falta la credencial Bearer.")
    return user_from_token(session, token.strip(), "access")[0]


def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    if not user.is_admin:
        raise AuthError(403, "forbidden", "Se requiere ser administrador.")
    return user
