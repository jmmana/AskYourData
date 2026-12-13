"""Demos de ejemplo: listar y cargar (docs/API.md#demos, ADR 0011).

`main.create_app` incluye este router con `require_admin`.
"""

import uuid
from typing import Annotated, Literal

from cryptography.fernet import MultiFernet
from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.datasources import get_request_cipher
from app.api.errors import ApiError
from app.db.models import Datasource
from app.db.session import get_session
from app.demo import catalog
from app.demo.catalog import DemoSpec

router = APIRouter(prefix="/demos", tags=["demos"])
SessionDep = Annotated[Session, Depends(get_session)]
CipherDep = Annotated[MultiFernet, Depends(get_request_cipher)]


class DemoOut(BaseModel):
    id: str
    name: str
    description: str
    tables: int
    approx_size_mb: int
    approx_seconds: int
    uses_internet: bool = False
    status: Literal["available", "loaded"]
    datasource_id: uuid.UUID | None = None


def _out(spec: DemoSpec, datasource: Datasource | None) -> DemoOut:
    return DemoOut(
        id=spec.id,
        name=spec.name,
        description=spec.description,
        tables=spec.tables,
        approx_size_mb=spec.approx_size_mb,
        approx_seconds=spec.approx_seconds,
        status="loaded" if datasource else "available",
        datasource_id=datasource.id if datasource else None,
    )


@router.get("", summary="Demos disponibles, con su tamaño y estado")
def list_demos(session: SessionDep) -> list[DemoOut]:
    return [_out(s, catalog.find_datasource(session, s)) for s in catalog.DEMOS.values()]


@router.post(
    "/{demo_id}",
    summary="Cargar una demo (idempotente)",
    description="Genera la base sin internet, crea la fuente y publica su modelo semántico v1. "
    "`201` si la creó; `200` si ya estaba cargada. `404` si el id no existe.",
    responses={201: {"model": DemoOut}},
)
def activate_demo(
    demo_id: str, session: SessionDep, cipher: CipherDep, response: Response
) -> DemoOut:
    try:
        datasource, created = catalog.activate(session, cipher, demo_id)
    except catalog.UnknownDemoError:
        raise ApiError(404, "demo_not_found", f"No existe la demo «{demo_id}».") from None
    response.status_code = 201 if created else 200
    return _out(catalog.get_spec(demo_id), datasource)
