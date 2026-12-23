"""Preguntas guardadas (docs/API.md#preguntas-guardadas).

Se guarda el plan que ya respondió una pregunta, no sus datos ni su SQL final: al ejecutarla
(`saved_question_id` en `POST /chat` y `/chat/stream`) el motor arma la consulta de nuevo, con el
período al día y los permisos que la persona tenga en ese momento, sin llamar a la IA.

Cada usuario ve solo las suyas; una ajena responde 404, igual que una inexistente. La excepción es
ejecutarla: también se puede si está en un tablero compartido, con los permisos de quien la ejecuta.
"""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agent.plan import Plan
from app.api.errors import ApiError
from app.db.models import (
    Conversation,
    Dashboard,
    DashboardItem,
    Message,
    QueryRun,
    SavedQuestion,
    User,
)
from app.db.session import get_session
from app.security.auth import get_current_user

router = APIRouter(prefix="/saved-questions", tags=["preguntas guardadas"])

SessionDep = Annotated[Session, Depends(get_session)]
UserDep = Annotated[User, Depends(get_current_user)]

MAX_SAVED = 200  # por usuario


class SavedQuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: uuid.UUID
    message_id: uuid.UUID = Field(description="La respuesta: el `turn_id` del turno")
    name: str = Field(min_length=1, max_length=255, pattern=r"\S")


class SavedQuestionOut(BaseModel):
    id: uuid.UUID
    name: str
    datasource_id: uuid.UUID
    kind: Literal["metric", "sql"] = Field(
        description="`metric`: el período se recalcula al ejecutarla. `sql`: consulta a la "
        "medida, con las fechas que se escribieron en ella"
    )
    created_at: datetime


def question_out(saved: SavedQuestion) -> SavedQuestionOut:
    return SavedQuestionOut(
        id=saved.id,
        name=saved.name,
        datasource_id=saved.datasource_id,
        kind="sql" if saved.plan.get("intent") == "sql" else "metric",
        created_at=saved.created_at,
    )


def get_own_question(session: Session, user: User, question_id: uuid.UUID) -> SavedQuestion:
    saved = session.scalar(
        select(SavedQuestion).where(
            SavedQuestion.id == question_id, SavedQuestion.user_id == user.id
        )
    )
    if saved is None:
        raise ApiError(404, "saved_question_not_found", "La pregunta guardada no existe")
    return saved


def get_runnable_question(
    session: Session, user: User, question_id: uuid.UUID, datasource_id: uuid.UUID
) -> SavedQuestion:
    """La pregunta propia, o la de un tablero compartido por su dueño.

    `datasource_id` es la fuente a la que ya se comprobó que `user` tiene acceso: una pregunta ajena
    de otra fuente responde 404, para no confirmar que existe.
    """
    shared = (
        select(DashboardItem.saved_question_id)
        .join(Dashboard, Dashboard.id == DashboardItem.dashboard_id)
        .where(DashboardItem.saved_question_id == question_id, Dashboard.shared)
    )
    found = session.scalar(
        select(SavedQuestion).where(
            SavedQuestion.id.in_(shared),
            SavedQuestion.user_id != user.id,
            SavedQuestion.datasource_id == datasource_id,
        )
    )
    return found or get_own_question(session, user, question_id)


def saved_plan(saved: SavedQuestion) -> Plan:
    try:
        return Plan.model_validate(saved.plan)
    except ValidationError as exc:  # la guardó una versión con otro formato de plan
        raise ApiError(
            409,
            "saved_question_outdated",
            "Esta pregunta ya no sirve: guárdala de nuevo",
        ) from exc


@router.get("", summary="Preguntas guardadas del usuario, las más recientes primero")
def list_saved_questions(session: SessionDep, user: UserDep) -> list[SavedQuestionOut]:
    rows = session.scalars(
        select(SavedQuestion)
        .where(SavedQuestion.user_id == user.id)
        .order_by(SavedQuestion.created_at.desc(), SavedQuestion.id)
    ).all()
    return [question_out(row) for row in rows]


@router.post("", status_code=201, summary="Guarda la pregunta de una respuesta propia")
def save_question(body: SavedQuestionIn, session: SessionDep, user: UserDep) -> SavedQuestionOut:
    found = session.execute(
        select(QueryRun, Conversation.datasource_id)
        .join(Message, Message.id == QueryRun.message_id)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(
            Message.id == body.message_id,
            Conversation.id == body.conversation_id,
            Conversation.user_id == user.id,
        )
    ).first()
    if found is None:
        raise ApiError(404, "message_not_found", "La respuesta no existe")
    run, datasource_id = found
    if run.executed_plan is None:
        raise ApiError(
            409,
            "question_not_saveable",
            "Solo se guardan respuestas con datos. Si es de antes de actualizar, repítela",
        )
    count = session.scalar(
        select(func.count()).select_from(SavedQuestion).where(SavedQuestion.user_id == user.id)
    )
    if (count or 0) >= MAX_SAVED:
        raise ApiError(
            409, "saved_question_limit", f"Llegaste al máximo de {MAX_SAVED} preguntas guardadas"
        )
    saved = SavedQuestion(
        user_id=user.id,
        datasource_id=datasource_id,
        name=body.name.strip(),
        plan=run.executed_plan,
    )
    session.add(saved)
    session.commit()
    return question_out(saved)


@router.delete("/{question_id}", status_code=204, summary="Eliminar")
def delete_saved_question(question_id: uuid.UUID, session: SessionDep, user: UserDep) -> Response:
    session.delete(get_own_question(session, user, question_id))
    session.commit()
    return Response(status_code=204)
