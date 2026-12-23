"""Endpoints de fuentes de datos (docs/API.md#fuentes-de-datos)."""

import uuid
from datetime import UTC, datetime
from typing import Annotated, Literal

from cryptography.fernet import MultiFernet
from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.db.models import Datasource, User
from app.db.session import get_session
from app.engine.connections import (
    ConnectionFailure,
    InvalidUrlError,
    UnknownSchemeError,
    check_connection,
    classify_error,
    database_name,
    dialect_from_url,
    mask_url,
    normalize_url,
    validate_url,
)
from app.engine.dialects import Dialect
from app.security.auth import get_current_user, require_admin
from app.security.crypto import SecretKeyError, decrypt, encrypt, get_cipher
from app.security.grants import visible_datasources
from app.semantic.auto import AutoModelError, ensure_published_model
from app.semantic.introspect import MAX_TABLES, TooManyTablesError, introspect
from app.semantic.schema import Relationship, TableStructure

router = APIRouter(prefix="/datasources", tags=["fuentes de datos"])
# Ver la lista basta con sesión (solo las fuentes con permiso); crear, cambiar, borrar y probar es
# administración (API.md).
ADMIN = [Depends(require_admin)]

Privacy = Literal["schema", "aggregates", "samples"]
MaxRows = Annotated[int, Field(ge=1, le=100_000)]
TimeoutSeconds = Annotated[int, Field(ge=1, le=600)]
Name = Annotated[str, Field(min_length=1, max_length=255)]
ErrorKind = Literal["auth", "network", "driver_missing", "unknown"]


class DatasourceCreate(BaseModel):
    """Basta la URL: el dialecto sale del motor de la URL y el nombre, de la base."""

    model_config = ConfigDict(extra="forbid")

    # Opcionales sin `null` en el esquema: el contrato publicado los describe igual que antes
    # (mismo enum de dialectos), solo que ya no son obligatorios. Un `anyOf` con null lo leería
    # el control de contrato como una eliminación de valores del enum.
    name: Name | SkipJsonSchema[None] = Field(
        default=None, description="Por defecto, el nombre de la base en la URL (único)"
    )
    dialect: Dialect | SkipJsonSchema[None] = Field(
        default=None, description="Por defecto, el del motor de la URL (`postgresql://`…)"
    )
    url: Annotated[str, Field(min_length=1)]
    execute: bool = Field(
        default=True,
        description="Ejecuta las consultas (solo lectura, con `max_rows` y `timeout_seconds`); "
        "`false` solo genera el SQL",
    )
    max_rows: MaxRows = 1000
    timeout_seconds: TimeoutSeconds = 30
    privacy: Privacy = "schema"
    analysis: bool = False


class DatasourceUpdate(BaseModel):
    """Todos los campos son opcionales; ``url`` solo se reemplaza si se envía."""

    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    dialect: Dialect | None = None
    url: Annotated[str, Field(min_length=1)] | None = None
    execute: bool | None = None
    max_rows: MaxRows | None = None
    timeout_seconds: TimeoutSeconds | None = None
    privacy: Privacy | None = None
    analysis: bool | None = None


class DatasourceOut(BaseModel):
    id: uuid.UUID
    name: str
    dialect: str
    url: str = Field(
        description="URL con usuario y contraseña ocultos; `***` para quien no administra"
    )
    execute: bool
    max_rows: int
    timeout_seconds: int
    privacy: str
    analysis: bool = False
    managed_by: str
    last_test_ok: bool | None = None
    last_test_at: datetime | None = None
    last_test_error_kind: ErrorKind | None = None


class DatasourceCreated(DatasourceOut):
    model_ready: bool = Field(
        description="El modelo semántico quedó publicado: ya se puede preguntar en el chat"
    )
    model_error: str | None = Field(
        default=None,
        description="Por qué no se pudo leer el esquema (sin URL ni credenciales); se reintenta "
        "con `POST /datasources/{id}/semantic/auto` o al preguntar en el chat",
    )


class TestError(BaseModel):
    kind: ErrorKind
    message: str


class TestResult(BaseModel):
    __test__ = False  # no es una clase de prueba para pytest

    ok: bool
    latency_ms: int | None = None
    server_version: str | None = None
    error: TestError | None = None


class IntrospectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemas: list[str] | None = Field(default=None, description="Solo estos esquemas")
    table_pattern: str | None = Field(
        default=None, description="Comodines `*` y `?` sobre el nombre de la tabla"
    )
    sample_values: bool = False


class IssueOut(BaseModel):
    path: str
    message: str


class IntrospectPreview(BaseModel):
    schemas: list[str]
    tables: list[TableStructure]
    relationships: list[Relationship]
    warnings: list[IssueOut]


def get_request_cipher() -> MultiFernet:
    # Envoltorio sin parámetros: FastAPI no debe leer `settings` de `get_cipher` como entrada.
    return get_cipher()


SessionDep = Annotated[Session, Depends(get_session)]
CipherDep = Annotated[MultiFernet, Depends(get_request_cipher)]


def _out(datasource: Datasource, cipher: MultiFernet) -> DatasourceOut:
    try:
        url = mask_url(decrypt(datasource.url_encrypted, cipher))
    except SecretKeyError:
        url = "***"  # la lista debe poder verse aunque la llave haya cambiado
    return DatasourceOut(
        id=datasource.id,
        name=datasource.name,
        dialect=datasource.dialect,
        url=url,
        execute=datasource.execute,
        max_rows=datasource.max_rows,
        timeout_seconds=datasource.timeout_seconds,
        privacy=datasource.privacy,
        analysis=datasource.analysis,
        managed_by=datasource.managed_by,
        last_test_ok=datasource.last_test_ok,
        last_test_at=datasource.last_test_at,
        last_test_error_kind=datasource.last_test_error_kind,
    )


def _get_or_404(session: Session, datasource_id: uuid.UUID) -> Datasource:
    datasource = session.get(Datasource, datasource_id)
    if datasource is None:
        raise ApiError(404, "datasource_not_found", "La fuente de datos no existe")
    return datasource


def _check_url(url: str) -> None:
    try:
        validate_url(url)
    except InvalidUrlError as exc:
        raise ApiError(422, "invalid_url", str(exc)) from exc


def _dialect_of(url: str) -> Dialect:
    try:
        return dialect_from_url(url)
    except InvalidUrlError as exc:
        raise ApiError(422, "invalid_url", str(exc)) from exc
    except UnknownSchemeError as exc:
        raise ApiError(422, "unknown_url_scheme", str(exc)) from exc


def _free_name(session: Session, base: str) -> str:
    """`base`, o `base (2)`, `base (3)`… si ya hay una fuente con ese nombre."""
    base = base[:240]
    taken = set(session.scalars(select(Datasource.name)))
    candidate, number = base, 1
    while candidate in taken:
        number += 1
        candidate = f"{base} ({number})"
    return candidate


def _check_name_free(session: Session, name: str, own_id: uuid.UUID | None = None) -> None:
    existing = session.scalar(select(Datasource.id).where(Datasource.name == name))
    if existing is not None and existing != own_id:
        raise ApiError(409, "name_taken", f"Ya existe una fuente de datos llamada «{name}»")


def _ensure_editable(datasource: Datasource) -> None:
    if datasource.managed_by == "config":
        raise ApiError(
            409,
            "managed_by_config",
            "La fuente viene del archivo de configuración: edítala allí",
        )


def _save_test(session: Session, datasource: Datasource, ok: bool, error_kind: str | None) -> None:
    """Guarda el resultado de la prueba: solo el tipo de error, sin URL ni mensaje."""
    datasource.last_test_ok = ok
    datasource.last_test_at = datetime.now(UTC)
    datasource.last_test_error_kind = None if ok else (error_kind or "unknown")
    session.commit()


@router.get("", summary="Fuentes que el usuario puede consultar (URL enmascarada)")
def list_datasources(
    session: SessionDep, cipher: CipherDep, user: Annotated[User, Depends(get_current_user)]
) -> list[DatasourceOut]:
    rows = session.scalars(select(Datasource).order_by(Datasource.name))
    allowed = visible_datasources(session, user)
    if allowed is None:
        return [_out(row, cipher) for row in rows]
    # Sin permiso no se sabe que la fuente existe, y el servidor solo lo ve quien administra.
    return [
        _out(row, cipher).model_copy(update={"url": "***"}) for row in rows if row.id in allowed
    ]


@router.post(
    "",
    status_code=201,
    summary="Conecta una base: con la URL basta; publica su modelo leyendo el esquema",
    dependencies=ADMIN,
)
def create_datasource(
    body: DatasourceCreate, session: SessionDep, cipher: CipherDep
) -> DatasourceCreated:
    url = normalize_url(body.url)
    _check_url(url)
    dialect = body.dialect or _dialect_of(url)
    if body.name is not None:
        name = body.name
        _check_name_free(session, name)
    else:
        name = _free_name(session, database_name(url) or dialect)
    datasource = Datasource(
        name=name,
        dialect=dialect,
        url_encrypted=encrypt(url, cipher),
        execute=body.execute,
        max_rows=body.max_rows,
        timeout_seconds=body.timeout_seconds,
        privacy=body.privacy,
        analysis=body.analysis,
        managed_by="ui",
    )
    session.add(datasource)
    session.commit()
    # Mejor esfuerzo: si la base no responde, la fuente queda creada y el modelo se genera
    # al reintentar o al preguntar en el chat.
    error = None
    try:
        ensure_published_model(session, datasource, cipher)
    except AutoModelError as exc:
        error = exc.message
    return DatasourceCreated(
        **_out(datasource, cipher).model_dump(), model_ready=error is None, model_error=error
    )


@router.patch("/{datasource_id}", summary="Actualiza una fuente de datos", dependencies=ADMIN)
def update_datasource(
    datasource_id: uuid.UUID, body: DatasourceUpdate, session: SessionDep, cipher: CipherDep
) -> DatasourceOut:
    datasource = _get_or_404(session, datasource_id)
    _ensure_editable(datasource)
    changes = body.model_dump(exclude_unset=True)
    # Un null explícito no tiene sentido en estos campos: se ignora.
    changes = {key: value for key, value in changes.items() if value is not None}
    if "name" in changes:
        _check_name_free(session, changes["name"], datasource.id)
    if "url" in changes:
        url = normalize_url(changes.pop("url"))
        _check_url(url)
        datasource.url_encrypted = encrypt(url, cipher)
    for key, value in changes.items():
        setattr(datasource, key, value)
    session.commit()
    return _out(datasource, cipher)


@router.delete(
    "/{datasource_id}", status_code=204, summary="Elimina una fuente de datos", dependencies=ADMIN
)
def delete_datasource(datasource_id: uuid.UUID, session: SessionDep) -> Response:
    datasource = _get_or_404(session, datasource_id)
    _ensure_editable(datasource)
    session.delete(datasource)
    session.commit()
    return Response(status_code=204)


@router.post(
    "/{datasource_id}/semantic/introspect",
    summary="Lee la estructura de la base conectada (vista previa, no guarda)",
    dependencies=ADMIN,
)
def introspect_datasource(
    datasource_id: uuid.UUID, body: IntrospectRequest, session: SessionDep, cipher: CipherDep
) -> IntrospectPreview:
    datasource = _get_or_404(session, datasource_id)
    try:
        url = decrypt(datasource.url_encrypted, cipher)
    except SecretKeyError as exc:
        raise ApiError(409, "secret_key_changed", str(exc)) from exc
    dialect: Dialect = datasource.dialect  # type: ignore[assignment]
    try:
        found = introspect(url, datasource, body.schemas, body.table_pattern, body.sample_values)
    except TooManyTablesError as exc:
        raise ApiError(
            422, "too_many_tables", str(exc), {"tables": exc.found, "max": MAX_TABLES}
        ) from exc
    except Exception as exc:  # fallo de conexión o de lectura: se clasifica sin filtrar la URL
        failure = classify_error(exc, dialect)
        raise ApiError(502, f"introspection_{failure.kind}", failure.message) from exc
    return IntrospectPreview(
        schemas=found.schemas,
        tables=[*found.tables],
        relationships=found.relationships,
        warnings=[IssueOut(path=i.path, message=i.message) for i in found.warnings],
    )


@router.post("/{datasource_id}/test", summary="Prueba la conexión", dependencies=ADMIN)
def test_datasource(datasource_id: uuid.UUID, session: SessionDep, cipher: CipherDep) -> TestResult:
    datasource = _get_or_404(session, datasource_id)
    try:
        url = decrypt(datasource.url_encrypted, cipher)
    except SecretKeyError as exc:
        _save_test(session, datasource, False, "unknown")
        return TestResult(ok=False, error=TestError(kind="unknown", message=str(exc)))
    dialect: Dialect = datasource.dialect  # type: ignore[assignment]
    result = check_connection(url, dialect, datasource.timeout_seconds)
    failure: ConnectionFailure | None = result.error
    _save_test(session, datasource, result.ok, failure.kind if failure else None)
    return TestResult(
        ok=result.ok,
        latency_ms=result.latency_ms,
        server_version=result.server_version,
        error=TestError(kind=failure.kind, message=failure.message) if failure else None,
    )
