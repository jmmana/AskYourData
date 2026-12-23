"""Catálogo de demos y su activación (ADR 0011, issue #267).

Cada demo se genera en el servidor con su semilla (sin internet; el generador va en la imagen),
se registra como fuente de datos y publica la versión 1 de su modelo semántico. Activar es
idempotente: si la fuente ya existe no se crea nada.
"""

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml
from cryptography.fernet import MultiFernet
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Datasource
from app.demo import omnicanal_seed, seed
from app.security.crypto import encrypt
from app.semantic import store
from app.semantic.schema import parse_semantic_model

SEED = 42


@dataclass(frozen=True)
class DemoSpec:
    id: str
    name: str  # nombre de la fuente de datos que crea
    description: str
    tables: int
    approx_size_mb: int
    approx_seconds: int
    db_file: str
    model_dir: str
    generate: Callable[[Path, int, date | None], object]


DEMOS: dict[str, DemoSpec] = {
    "ventas": DemoSpec(
        id="ventas",
        name="Ventas (demo)",
        description="Ventas de una cadena en Colombia: 7 tablas, sucursales, productos y facturas.",
        tables=7,
        approx_size_mb=8,
        approx_seconds=5,
        db_file="ventas.db",
        model_dir="ventas",
        generate=seed.generar,
    ),
    "omnicanal": DemoSpec(
        id="omnicanal",
        name="Comercio omnicanal (demo)",
        description=(
            "Comercio omnicanal: 26 tablas con jerarquías profundas (geografía, catálogo, "
            "ventas, pagos, inventario, compras, envíos, posventa y gastos)."
        ),
        tables=26,
        approx_size_mb=10,
        approx_seconds=5,
        db_file="omnicanal.db",
        model_dir="omnicanal",
        generate=omnicanal_seed.generar,
    ),
}


class UnknownDemoError(KeyError):
    """El id no está en el catálogo."""


def get_spec(demo_id: str) -> DemoSpec:
    try:
        return DEMOS[demo_id]
    except KeyError:
        raise UnknownDemoError(demo_id) from None


DEFAULT_DATA_DIR = Path("/data")


def demo_dir() -> Path:
    """Carpeta donde se generan las bases de las demos.

    `ASKYOURDATA_DATA_DIR` manda. Sin ella, `/data` (el volumen de la imagen) si existe;
    fuera de la imagen (desarrollo con `uv run uvicorn`) no existe y no se puede crear sin
    permisos, así que se usa `./data` junto a la base de la app.
    """
    configured = os.environ.get("ASKYOURDATA_DATA_DIR")
    if configured:
        return Path(configured) / "demo"
    base = DEFAULT_DATA_DIR if DEFAULT_DATA_DIR.is_dir() else Path("data")
    return base / "demo"


def model_file(spec: DemoSpec) -> Path:
    # En la imagen: /app/examples; en el repositorio: <raíz>/examples.
    here = Path(__file__).resolve()
    for root in (here.parents[2], here.parents[3]):
        candidate = root / "examples" / spec.model_dir / "semantic-model.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No se encontró examples/{spec.model_dir}/semantic-model.yaml")


def find_datasource(session: Session, spec: DemoSpec) -> Datasource | None:
    return session.scalar(select(Datasource).where(Datasource.name == spec.name))


def _is_current(spec: DemoSpec, path: Path) -> bool:
    """Si la base ya generada tiene las tablas de esta versión de la demo."""
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            query = "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
            return bool(conn.execute(query).fetchone()[0] == spec.tables)
    except sqlite3.Error:
        return False


def ensure_db(spec: DemoSpec, directory: Path | None = None) -> Path:
    """Devuelve la base de la demo; la genera (en un temporal, luego se renombra) si falta o
    si es de una versión con otras tablas, que no cuadraría con el modelo semántico."""
    path = (directory or demo_dir()) / spec.db_file
    if not path.is_file() or not _is_current(spec, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            spec.generate(tmp, SEED, None)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def activate(
    session: Session, cipher: MultiFernet, demo_id: str, directory: Path | None = None
) -> tuple[Datasource, bool]:
    """Carga la demo: devuelve la fuente y `True` si la creó, `False` si ya estaba cargada."""
    spec = get_spec(demo_id)
    existing = find_datasource(session, spec)
    if existing is not None:
        return existing, False
    path = ensure_db(spec, directory)
    model = parse_semantic_model(yaml.safe_load(model_file(spec).read_text(encoding="utf-8")))
    datasource = Datasource(
        name=spec.name,
        dialect="sqlite",
        url_encrypted=encrypt(f"sqlite:///{path}", cipher),
        execute=True,
        privacy="aggregates",
        managed_by="ui",
    )
    session.add(datasource)
    try:
        session.commit()
    except IntegrityError:
        # La unicidad de `datasource.name` la garantiza la base: otra petición (u otro worker)
        # ganó la carrera; se devuelve su fuente en vez de crear una segunda.
        session.rollback()
        winner = find_datasource(session, spec)
        if winner is None:
            raise
        return winner, False
    store.publish(session, datasource.id, model, base_version=0)
    return datasource, True
