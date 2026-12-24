"""Tableros (docs/API.md#tableros): preguntas guardadas que se ven juntas.

Un tablero solo guarda qué preguntas lleva y en qué orden. Cada panel se ejecuta aparte con
`POST /chat` y `saved_question_id`, así que los permisos y el período son los del momento.

Cada usuario ve los suyos y, sin poder cambiarlos, los que otros comparten. Compartir no da acceso a
datos: cada panel se consulta con el rol y los filtros de quien lo mira.
"""

import uuid
from collections import defaultdict
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.api.saved_questions import SavedQuestionOut, question_out
from app.db.models import Dashboard, DashboardItem, SavedQuestion, User
from app.db.session import get_session
from app.security.auth import get_current_user
from app.security.grants import visible_datasources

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
    shared: bool = False


class DashboardPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    question_ids: QuestionIds | None = Field(
        default=None, description="Reemplaza la lista completa; sin él, queda como estaba"
    )
    shared: bool | None = None


class DashboardOut(BaseModel):
    id: uuid.UUID
    name: str
    question_ids: list[uuid.UUID]
    questions: list[SavedQuestionOut] = Field(
        description="Las preguntas de `question_ids`, en el mismo orden"
    )
    shared: bool = Field(description="Lo ven también los demás usuarios, sin poder cambiarlo")
    is_owner: bool = Field(description="Es de quien consulta: puede editarlo y eliminarlo")
    owner: str = Field(description="Correo de quien lo creó")
    hidden_panels: int = Field(
        description="Paneles que no se incluyen porque quien consulta no tiene acceso a su fuente"
    )
    created_at: datetime


def visible_dashboards(session: Session, user: User, rows: list[Dashboard]) -> list[DashboardOut]:
    """Los tableros como los ve `user`. De uno ajeno solo salen los paneles de fuentes a las que
    tiene acceso; si no queda ninguno, tampoco sale el tablero."""
    panels: defaultdict[uuid.UUID, list[SavedQuestion]] = defaultdict(list)
    items = session.execute(
        select(DashboardItem.dashboard_id, SavedQuestion)
        .join(SavedQuestion, SavedQuestion.id == DashboardItem.saved_question_id)
        .where(DashboardItem.dashboard_id.in_([row.id for row in rows]))
        .order_by(DashboardItem.position)
    )
    for dashboard_id, question in items:
        panels[dashboard_id].append(question)
    owners = {
        owner_id: email
        for owner_id, email in session.execute(
            select(User.id, User.email).where(User.id.in_({row.user_id for row in rows}))
        )
    }
    visible = visible_datasources(session, user)
    out = []
    for row in rows:
        own = row.user_id == user.id
        shown = [
            question
            for question in panels[row.id]
            if own or visible is None or question.datasource_id in visible
        ]
        if not own and not shown:
            continue
        out.append(
            DashboardOut(
                id=row.id,
                name=row.name,
                question_ids=[question.id for question in shown],
                questions=[question_out(question) for question in shown],
                shared=row.shared,
                is_owner=own,
                owner=owners[row.user_id],
                hidden_panels=len(panels[row.id]) - len(shown),
                created_at=row.created_at,
            )
        )
    return out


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


@router.get("", summary="Tableros propios y, después, los compartidos por otros")
def list_dashboards(session: SessionDep, user: UserDep) -> list[DashboardOut]:
    rows = session.scalars(
        select(Dashboard)
        .where(or_(Dashboard.user_id == user.id, Dashboard.shared))
        .order_by(Dashboard.user_id != user.id, func.lower(Dashboard.name), Dashboard.id)
    ).all()
    return visible_dashboards(session, user, list(rows))


@router.post("", status_code=201, summary="Crea un tablero con preguntas guardadas propias")
def create_dashboard(body: DashboardIn, session: SessionDep, user: UserDep) -> DashboardOut:
    count = session.scalar(
        select(func.count()).select_from(Dashboard).where(Dashboard.user_id == user.id)
    )
    if (count or 0) >= MAX_DASHBOARDS:
        raise ApiError(409, "dashboard_limit", f"Llegaste al máximo de {MAX_DASHBOARDS} tableros")
    dashboard = Dashboard(user_id=user.id, name=body.name.strip(), shared=body.shared)
    session.add(dashboard)
    session.flush()
    _set_panels(session, user, dashboard, body.question_ids)
    session.commit()
    return visible_dashboards(session, user, [dashboard])[0]


@router.patch("/{dashboard_id}", summary="Cambia el nombre, los paneles o si se comparte")
def update_dashboard(
    dashboard_id: uuid.UUID, body: DashboardPatch, session: SessionDep, user: UserDep
) -> DashboardOut:
    dashboard = _get_own(session, user, dashboard_id)
    if body.name is not None:
        dashboard.name = body.name.strip()
    if body.shared is not None:
        dashboard.shared = body.shared
    if body.question_ids is not None:
        _set_panels(session, user, dashboard, body.question_ids)
    session.commit()
    return visible_dashboards(session, user, [dashboard])[0]


@router.delete("/{dashboard_id}", status_code=204, summary="Eliminar (las preguntas se conservan)")
def delete_dashboard(dashboard_id: uuid.UUID, session: SessionDep, user: UserDep) -> Response:
    session.delete(_get_own(session, user, dashboard_id))
    session.commit()
    return Response(status_code=204)
