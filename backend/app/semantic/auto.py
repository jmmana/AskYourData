"""Modelo semántico automático: conectar la base y usarla.

Si una fuente no tiene modelo publicado, se lee su esquema con la misma introspección de la
pestaña Importar del Estudio (`app.semantic.introspect`), se arma el modelo con la misma fusión
(`app.semantic.merge.merge_import`) y se publica como versión 1 (`app.semantic.store.publish`),
marcada en el historial como generada automáticamente.

Sin IA y sin inventar nada: tablas, columnas con su tipo, llaves primarias, relaciones de las
llaves foráneas y un rol por defecto que lee todas las tablas, sin filtros por fila. No hay
métricas: el agente responde con SQL libre validado por el guardián. Un modelo que ya existe
(curado a mano o importado) nunca se toca.
"""

import logging

from cryptography.fernet import MultiFernet
from sqlalchemy.orm import Session

from app.db.models import Datasource, SemanticModelVersion
from app.engine.connections import classify_error, missing_sqlite_file
from app.engine.dialects import Dialect
from app.security.crypto import SecretKeyError, decrypt
from app.semantic import store
from app.semantic.introspect import MAX_TABLES, TooManyTablesError, introspect
from app.semantic.merge import Imported, merge_import
from app.semantic.schema import SemanticModel, SemanticModelError, parse_semantic_model

logger = logging.getLogger(__name__)

AUTO_ROLE = "lectura"
AUTO_ROLE_DESCRIPTION = "Lee todas las tablas (rol creado al conectar la base)"
ERROR_PREFIX = "No se pudo leer el esquema de la base"


class AutoModelError(Exception):
    """No se pudo generar el modelo. `message` se puede mostrar: no trae la URL ni credenciales."""

    def __init__(self, status_code: int, code: str, reason: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = f"{ERROR_PREFIX}: {reason}"
        super().__init__(self.message)


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def build_model(datasource: Datasource, url: str) -> SemanticModel:
    """Lee el esquema de la base y arma el modelo (no guarda nada).

    Lanza `AutoModelError` si la base no responde, no tiene tablas visibles o tiene demasiadas.
    """
    dialect: Dialect = datasource.dialect  # type: ignore[assignment]
    if missing_sqlite_file(url):
        # Conectarse crearía un archivo vacío: mejor decirlo.
        raise AutoModelError(422, "schema_unreadable", "el archivo de la base SQLite no existe")
    try:
        found = introspect(url, datasource)
    except TooManyTablesError as exc:
        raise AutoModelError(
            422,
            "too_many_tables",
            f"tiene {exc.found} tablas y el máximo es {MAX_TABLES}: conéctala con un usuario que "
            "vea solo las tablas del negocio",
        ) from exc
    except Exception as exc:  # conexión o lectura: se clasifica sin filtrar la URL
        failure = classify_error(exc, dialect)
        raise AutoModelError(502, "schema_unreadable", _lower_first(failure.message)) from exc
    if not found.tables:
        raise AutoModelError(
            422, "schema_unreadable", "no hay tablas que el usuario de la conexión pueda ver"
        )
    imported = Imported(found.tables, found.relationships, found.warnings)
    try:
        merged = merge_import(None, imported, datasource.name)
        data = store.dump_model(merged.model)
        data["dialect"] = dialect
        data["security"] = {
            "default_role": AUTO_ROLE,
            "roles": [{"name": AUTO_ROLE, "description": AUTO_ROLE_DESCRIPTION}],
        }
        return parse_semantic_model(data)
    except SemanticModelError as exc:
        first = exc.issues[0] if exc.issues else None
        raise AutoModelError(
            422, "schema_unreadable", f"el esquema leído no forma un modelo válido ({first})"
        ) from exc


def ensure_published_model(
    session: Session, datasource: Datasource, cipher: MultiFernet
) -> SemanticModelVersion:
    """Versión vigente del modelo de la fuente; si no hay, la genera desde el esquema y la publica.

    Si ya hay un modelo, lo devuelve sin tocarlo. Lanza `AutoModelError` si no se pudo generar.
    """
    existing = store.current(session, datasource.id)
    if existing is not None:
        return existing
    try:
        url = decrypt(datasource.url_encrypted, cipher)
    except SecretKeyError as exc:
        raise AutoModelError(409, "secret_key_changed", _lower_first(str(exc))) from exc
    model = build_model(datasource, url)
    try:
        row = store.publish(session, datasource.id, model, base_version=0, auto_generated=True)
    except store.VersionConflictError:
        # Otra petición publicó primero (otra generación o un modelo hecho a mano): manda esa.
        winner = store.current(session, datasource.id)
        if winner is None:
            raise
        return winner
    logger.info(
        "Modelo semántico generado desde el esquema: fuente %s, %d tablas, %d relaciones",
        datasource.id,
        len(model.tables),
        len(model.relationships),
    )
    return row
