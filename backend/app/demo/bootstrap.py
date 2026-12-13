"""Arranque opcional de una demo para despliegues automáticos (ADR 0011).

Por defecto **no se crea nada**: el usuario elige la demo con la API (`GET/POST /api/v1/demos`).
Para despliegues sin intervención, `ASKYOURDATA_DEMO` la activa en el arranque:

- `true`, `1`, `yes`, `on` o `ventas`: carga «Ventas (demo)».
- `omnicanal`: carga «Comercio omnicanal (demo)».
- vacía, sin definir, `0`, `false`, `no` u `off`: no hace nada.

Uso (lo invoca `docker-entrypoint.sh`): `python -m app.demo.bootstrap`.
Es idempotente y solo actúa la primera vez: no hace nada si ya existe alguna fuente.
"""

import os
from pathlib import Path

from cryptography.fernet import MultiFernet
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Datasource
from app.db.session import get_engine
from app.demo import catalog
from app.security.crypto import get_cipher

DEMO_NAME = catalog.DEMOS["ventas"].name
_VENTAS = {"1", "true", "yes", "on", "ventas"}


def demo_choice() -> str | None:
    """Id de la demo pedida por `ASKYOURDATA_DEMO`, o `None` si no pidió ninguna."""
    value = os.environ.get("ASKYOURDATA_DEMO", "").strip().lower()
    if value in _VENTAS:
        return "ventas"
    return value if value in catalog.DEMOS else None


def demo_enabled() -> bool:
    return demo_choice() is not None


def demo_db_path() -> Path:
    return catalog.demo_dir() / "ventas.db"


def bootstrap_demo(session: Session, cipher: MultiFernet, db_path: Path | None = None) -> bool:
    """Carga la demo pedida por el entorno. Devuelve `True` si creó algo."""
    choice = demo_choice()
    if choice is None:
        return False
    if session.scalar(select(Datasource.id).limit(1)) is not None:
        return False
    directory = db_path.parent if db_path is not None else None
    if db_path is not None and not db_path.is_file():
        return False  # se pasó una base concreta que no existe: no se inventa otra
    _, created = catalog.activate(session, cipher, choice, directory)
    return created


def main() -> int:
    choice = demo_choice()
    factory = sessionmaker(bind=get_engine(), expire_on_commit=False)
    with factory() as session:
        created = bootstrap_demo(session, get_cipher())
    if created and choice:
        print(
            f"askyourdata: demo «{catalog.DEMOS[choice].name}» cargada con el modelo semántico v1"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
