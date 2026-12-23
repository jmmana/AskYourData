"""Modelos de la entrada a la app: cuentas externas, dos pasos, intentos, usos y sesiones."""

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
    Uuid,
    false,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UtcDateTime, now_utc


class UserIdentity(Base):
    """Cuenta externa (OpenID Connect) con la que entra un usuario. Se liga la primera vez por el
    correo y después manda `subject`, que el proveedor nunca reasigna; el correo sí puede cambiar de
    dueño."""

    __tablename__ = "user_identity"
    __table_args__ = (UniqueConstraint("user_id", "issuer"),)

    issuer: Mapped[str] = mapped_column(String(255), primary_key=True)
    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now_utc)


class LoginAttempt(Base):
    """Intento de inicio de sesión reciente. En la base y no en memoria para que el bloqueo
    cuente igual con varias réplicas."""

    __tablename__ = "login_attempt"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # SHA-256 del correo: lo escribe cualquiera sin sesión, así que no se guarda tal cual.
    email_hash: Mapped[str] = mapped_column(String(64), index=True)
    at: Mapped[float] = mapped_column(Float, index=True)  # segundos desde 1970


class TurnHit(Base):
    """Turno de chat reciente de un usuario o una API key. En la base y no en memoria para que el
    límite de uso cuente igual con varias réplicas. Se borra pasado un día."""

    __tablename__ = "turn_hit"
    __table_args__ = (Index("ix_turn_hit_key_at", "key", "at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    key: Mapped[str] = mapped_column(String(64))  # `user:<id>` o `key:<id>`
    at: Mapped[float] = mapped_column(Float, index=True)  # segundos desde 1970


class RevokedSession(Base):
    """Sesión cerrada por el usuario. Se guarda hasta que venza su último token posible."""

    __tablename__ = "revoked_session"

    session_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    expires_at: Mapped[float] = mapped_column(Float, index=True)  # segundos desde 1970


class TwoFactor(Base):
    """Verificación en dos pasos de un usuario. Sin fila, o con `enabled` en falso, no se pide."""

    __tablename__ = "two_factor"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("user.id", ondelete="CASCADE"), primary_key=True
    )
    # Cifrado con la llave de la app: el secreto TOTP y los hashes de los códigos de recuperación.
    data_encrypted: Mapped[bytes] = mapped_column(LargeBinary)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # Último intervalo de 30 s aceptado: un código visto por otra persona no sirve dos veces.
    last_counter: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now_utc)
