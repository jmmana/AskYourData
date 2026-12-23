"""Modelos ORM de la base de datos de la app (docs/ARQUITECTURA.md#modelo-de-datos-de-la-app)."""

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Numeric,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    Uuid,
    false,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class UtcDateTime(TypeDecorator[datetime]):
    """Fecha en UTC, siempre con zona. SQLite no la guarda y la devolvía sin ella: la API la enviaba
    así y el navegador la tomaba por hora local."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return _as_utc(value)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return _as_utc(value)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _now() -> datetime:
    return datetime.now(UTC)


class User(Base):
    __tablename__ = "user"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    # Va en cada token: al cambiar la contraseña sube, y los anteriores dejan de valer.
    session_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")

    grants: Mapped[list["Grant"]] = relationship(back_populates="user")


class UserIdentity(Base):
    """Cuenta externa (OpenID Connect) con la que entra un usuario. Se liga la primera vez por el
    correo y después manda `subject`, que el proveedor nunca reasigna; el correo sí puede cambiar de
    dueño."""

    __tablename__ = "user_identity"
    __table_args__ = (UniqueConstraint("user_id", "issuer"),)

    issuer: Mapped[str] = mapped_column(String(255), primary_key=True)
    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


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


class ApiKey(Base):
    """Credencial de servidor de otra aplicación. Solo se guarda el hash HMAC del secreto."""

    __tablename__ = "api_key"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255))
    prefix: Mapped[str] = mapped_column(String(50), unique=True)  # ayd_<id>, visible
    secret_hash: Mapped[str] = mapped_column(String(64))  # HMAC-SHA256 en hexadecimal
    scopes: Mapped[list[str]] = mapped_column(JSON, default=list)
    datasources: Mapped[list[str]] = mapped_column(JSON, default=list)
    allowed_roles: Mapped[list[str]] = mapped_column(JSON, default=list)
    allowed_origins: Mapped[list[str]] = mapped_column(JSON, default=list)
    rate_limit_per_minute: Mapped[int | None] = mapped_column(Integer, nullable=True)
    monthly_budget_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


class Datasource(Base):
    __tablename__ = "datasource"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), unique=True)
    dialect: Mapped[str] = mapped_column(String(50))
    url_encrypted: Mapped[bytes] = mapped_column(LargeBinary)
    execute: Mapped[bool] = mapped_column(Boolean, default=False)
    max_rows: Mapped[int] = mapped_column(Integer, default=1000)
    timeout_seconds: Mapped[int] = mapped_column(Integer, default=30)
    privacy: Mapped[str] = mapped_column(String(20), default="schema")  # schema|aggregates|samples
    managed_by: Mapped[str] = mapped_column(String(20), default="ui")  # ui | config
    # Análisis breve tras la respuesta (ADR 0010); apagado por defecto.
    analysis: Mapped[bool] = mapped_column(Boolean, default=False)
    # Última prueba de conexión: solo el tipo de error, nunca la URL ni el mensaje completo.
    last_test_ok: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    last_test_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    last_test_error_kind: Mapped[str | None] = mapped_column(String(20), nullable=True)

    grants: Mapped[list["Grant"]] = relationship(back_populates="datasource")
    versions: Mapped[list["SemanticModelVersion"]] = relationship(back_populates="datasource")


class Grant(Base):
    __tablename__ = "grant"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("user.id", ondelete="CASCADE"), primary_key=True
    )
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[str] = mapped_column(String(100))
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    user: Mapped[User] = relationship(back_populates="grants")
    datasource: Mapped[Datasource] = relationship(back_populates="grants")


class SemanticModelVersion(Base):
    __tablename__ = "semantic_model_version"
    __table_args__ = (UniqueConstraint("datasource_id", "version"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), index=True
    )
    version: Mapped[int] = mapped_column(Integer)
    model: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("user.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)
    # Generada sola desde el esquema de la base al conectarla (app/semantic/auto.py).
    auto_generated: Mapped[bool] = mapped_column(Boolean, default=False)

    datasource: Mapped[Datasource] = relationship(back_populates="versions")


class Diagram(Base):
    """Vista de tablas de una fuente: solo nombres y disposición, sin copia del modelo."""

    __tablename__ = "diagram"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255))
    tables: Mapped[list[str]] = mapped_column(JSON, default=list)
    layout: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # {positions, view}
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("user.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


class ModelNote(Base):
    """Nota de contexto para la IA, pegada a una tabla, columna o relación de la fuente."""

    __tablename__ = "model_note"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), index=True
    )
    target_kind: Mapped[str] = mapped_column(String(20))  # table | column | relationship
    target_ref: Mapped[str] = mapped_column(String(600))  # t | t.c | a.x->b.y
    text: Mapped[str] = mapped_column(Text)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("user.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


class ModelComment(Base):
    """Conversación entre personas sobre un destino del modelo; nunca llega a la IA."""

    __tablename__ = "model_comment"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), index=True
    )
    target_kind: Mapped[str] = mapped_column(String(20))
    target_ref: Mapped[str] = mapped_column(String(600))
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("model_comment.id", ondelete="CASCADE"), nullable=True, index=True
    )  # null: comentario raíz de un hilo
    text: Mapped[str] = mapped_column(Text)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False)  # solo en la raíz
    resolved_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("user.id", ondelete="SET NULL"), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("user.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)


class Provider(Base):
    __tablename__ = "provider"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), unique=True)
    kind: Mapped[str] = mapped_column(String(50))
    model: Mapped[str] = mapped_column(String(255))
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    secrets_encrypted: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    managed_by: Mapped[str] = mapped_column(String(20), default="ui")  # ui | config


class Conversation(Base):
    __tablename__ = "conversation"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("user.id", ondelete="CASCADE"), nullable=True, index=True
    )
    # La tabla API_KEY llega con la tarea de integraciones: por ahora sin clave foránea.
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    external_user_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    datasource_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasource.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(255), default="")
    # La abrió un panel de un tablero: no sale en la lista. Existe para la auditoría.
    hidden: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    last_plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", order_by="Message.created_at"
    )


class Message(Base):
    __tablename__ = "message"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversation.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(20))  # user | assistant
    content: Mapped[str] = mapped_column(Text)
    events: Mapped[list[Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    query_run: Mapped["QueryRun | None"] = relationship(back_populates="message", uselist=False)


class QueryRun(Base):
    __tablename__ = "query_run"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    message_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("message.id", ondelete="CASCADE"), unique=True
    )
    provider_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("provider.id", ondelete="SET NULL"), nullable=True, index=True
    )
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    origin: Mapped[str] = mapped_column(String(20))  # catalog | llm
    sql_final: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_table: Mapped[str | None] = mapped_column(String(255), nullable=True)
    filters_applied: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    elapsed_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6), nullable=True)
    status: Mapped[str] = mapped_column(String(20))  # ok | rejected | error
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now, index=True)
    # Auditoría (docs/SEGURIDAD.md#auditoría). Sin claves foráneas a propósito: el registro
    # sobrevive al borrado del usuario, la fuente o la key.
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    external_user_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    datasource_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    role: Mapped[str | None] = mapped_column(String(100), nullable=True)
    question: Mapped[str | None] = mapped_column(Text, nullable=True)
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    sql_candidate: Mapped[str | None] = mapped_column(Text, nullable=True)
    provider_kind: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    semantic_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(50), nullable=True)
    # Lo que opinó quien preguntó: `up`, `down` o nada.
    rating: Mapped[str | None] = mapped_column(String(10), nullable=True)
    rating_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    # El plan que respondió, tras las aclaraciones y reparaciones (`plan` es el que propuso la IA).
    # Solo en turnos con respuesta: es lo que se copia al guardar la pregunta.
    executed_plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Lo enviado a la IA, sin datos de la base (`privacy.stored_prompts`). Vacía si no se usó la IA;
    # nula en los turnos anteriores a la 0017 y en los que ya cumplieron su retención. Pesa: solo se
    # lee al pedirla.
    prompts: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True, deferred=True)

    message: Mapped[Message] = relationship(back_populates="query_run")


class AppSetting(Base):
    """Un ajuste que quien administra cambia desde la aplicación, por ejemplo la retención."""

    __tablename__ = "app_setting"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now, onupdate=_now)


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


class EvalRun(Base):
    __tablename__ = "eval_run"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    provider_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("provider.id", ondelete="CASCADE"), index=True
    )
    eval_set: Mapped[str] = mapped_column(String(255))
    accuracy: Mapped[float] = mapped_column(Float)
    p50_latency_ms: Mapped[float] = mapped_column(Float)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))
    details: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=_now)
