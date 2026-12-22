"""Tableros (docs/API.md#tableros): preguntas guardadas que se ven juntas.

Un tablero solo guarda qué preguntas lleva y en qué orden. Cada panel se ejecuta aparte con
`POST /chat` y `saved_question_id`, así que los permisos y el período son los del momento.

Cada usuario ve solo los suyos; uno ajeno responde 404, igual que uno inexistente.
"""

import uuid
from collections import defaultdict
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.db.models import Dashboard, DashboardItem, SavedQuestion, User
from app.db.session import get_session
from app.security.auth import get_current_user

router = APIRouter(prefix="/dashboards", tags=["tableros"])

SessionDep = Annotated[Session, Depends(get_session)]
UserDep = Annotated[User, Depends(get_current_user)]

MAX_DASHBOARDS = 50  # por usuario
MAX_PANELS = 12  # por tablero: cada panel es una consulta a la base

Name = Annotated[str, Field(min_length=1, max_length=255, pattern=r"\S")]
QuestionIds = Annotated[
    list[uuid.UUID],
    Field(max_length=MAX_PANELS, description="Preguntas guardadas, en el orden de los paneles"),
]


class DashboardIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    question_ids: QuestionIds = []


class DashboardPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    question_ids: QuestionIds | None = Field(
        default=None, description="Reemplaza la lista completa; sin él, queda como estaba"
    )


class DashboardOut(BaseModel):
    id: uuid.UUID
    name: str
    question_ids: list[uuid.UUID]
    created_at: datetime


def _out(session: Session, rows: list[Dashboard]) -> list[DashboardOut]:
    panels: defaultdict[uuid.UUID, list[uuid.UUID]] = defaultdict(list)
    items = session.scalars(
        select(DashboardItem)
        .where(DashboardItem.dashboard_id.in_([row.id for row in rows]))
        .order_by(DashboardItem.position)
    )
    for item in items:
        panels[item.dashboard_id].append(item.saved_question_id)
    return [
        DashboardOut(
            id=row.id, name=row.name, question_ids=panels[row.id], created_at=row.created_at
        )
        for row in rows
    ]


def _get_own(session: Session, user: User, dashboard_id: uuid.UUID) -> Dashboard:
    found = session.scalar(
        select(Dashboard).where(Dashboard.id == dashboard_id, Dashboard.user_id == user.id)
    )
    if found is None:
        raise ApiError(404, "dashboard_not_found", "El tablero no existe")
    return found


def _set_panels(
    session: Session, user: User, dashboard: Dashboard, question_ids: list[uuid.UUID]
) -> None:
    wanted = list(dict.fromkeys(question_ids))  # una pregunta repetida es un solo panel
    own = session.scalars(
        select(SavedQuestion.id).where(
            SavedQuestion.id.in_(wanted), SavedQuestion.user_id == user.id
        )
    ).all()
    if len(own) != len(wanted):
        raise ApiError(404, "saved_question_not_found", "La pregunta guardada no existe")
    session.execute(delete(DashboardItem).where(DashboardItem.dashboard_id == dashboard.id))
    session.add_all(
        DashboardItem(dashboard_id=dashboard.id, saved_question_id=question_id, position=i)
        for i, question_id in enumerate(wanted)
    )


@router.get("", summary="Tableros del usuario, por nombre")
def list_dashboards(session: SessionDep, user: UserDep) -> list[DashboardOut]:
    rows = session.scalars(
        select(Dashboard)
        .where(Dashboard.user_id == user.id)
        .order_by(func.lower(Dashboard.name), Dashboard.id)
    ).all()
    return _out(session, list(rows))


@router.post("", status_code=201, summary="Crea un tablero con preguntas guardadas propias")
def create_dashboard(body: DashboardIn, session: SessionDep, user: UserDep) -> DashboardOut:
    count = session.scalar(
        select(func.count()).select_from(Dashboard).where(Dashboard.user_id == user.id)
    )
    if (count or 0) >= MAX_DASHBOARDS:
        raise ApiError(409, "dashboard_limit", f"Llegaste al máximo de {MAX_DASHBOARDS} tableros")
    dashboard = Dashboard(user_id=user.id, name=body.name.strip())
    session.add(dashboard)
    session.flush()
    _set_panels(session, user, dashboard, body.question_ids)
    session.commit()
    return _out(session, [dashboard])[0]


@router.patch("/{dashboard_id}", summary="Cambia el nombre o los paneles")
def update_dashboard(
    dashboard_id: uuid.UUID, body: DashboardPatch, session: SessionDep, user: UserDep
) -> DashboardOut:
    dashboard = _get_own(session, user, dashboard_id)
    if body.name is not None:
        dashboard.name = body.name.strip()
    if body.question_ids is not None:
        _set_panels(session, user, dashboard, body.question_ids)
    session.commit()
    return _out(session, [dashboard])[0]


@router.delete("/{dashboard_id}", status_code=204, summary="Eliminar (las preguntas se conservan)")
def delete_dashboard(dashboard_id: uuid.UUID, session: SessionDep, user: UserDep) -> Response:
    session.delete(_get_own(session, user, dashboard_id))
    session.commit()
    return Response(status_code=204)
