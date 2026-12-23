"""Cuánto tiempo se guarda la auditoría (docs/API.md#administración-m3). Solo administradores."""

import logging
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.audit.retention import (
    MAX_DAYS,
    MIN_AUDIT_DAYS,
    Retention,
    apply_retention,
    count_expired,
    read_retention,
    save_retention,
)
from app.db.models import QueryRun, User
from app.db.session import get_session
from app.security.auth import require_admin

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/audit/retention", tags=["auditoría"])

SessionDep = Annotated[Session, Depends(get_session)]
AuditDays = Annotated[int | None, Field(ge=MIN_AUDIT_DAYS, le=MAX_DAYS)]
PromptsDays = Annotated[int | None, Field(ge=1, le=MAX_DAYS)]


class RetentionIn(BaseModel):
    # `null` es para siempre. Los dos son obligatorios: borrar no puede depender de un olvido.
    audit_days: AuditDays
    prompts_days: PromptsDays


class RetentionOut(RetentionIn):
    total: int
    oldest: datetime | None


class ExpiredOut(BaseModel):
    turns: int
    prompts: int


@router.get("", summary="Cuánto tiempo se guarda la auditoría")
def get_retention(session: SessionDep) -> RetentionOut:
    current = read_retention(session)
    total = session.scalar(select(func.count()).select_from(QueryRun)) or 0
    oldest = session.scalar(select(QueryRun.created_at).order_by(QueryRun.created_at).limit(1))
    return RetentionOut(
        audit_days=current.audit_days,
        prompts_days=current.prompts_days,
        total=total,
        oldest=oldest,
    )


@router.post("/preview", summary="Cuánto se borraría con esos plazos, sin borrar nada")
def preview_retention(body: RetentionIn, session: SessionDep) -> ExpiredOut:
    found = count_expired(session, Retention(body.audit_days, body.prompts_days))
    return ExpiredOut(turns=found.turns, prompts=found.prompts)


@router.put("", summary="Cambia los plazos y borra lo que ya los cumplió")
def put_retention(
    body: RetentionIn, session: SessionDep, admin: Annotated[User, Depends(require_admin)]
) -> ExpiredOut:
    save_retention(session, Retention(body.audit_days, body.prompts_days))
    logger.info(
        "Retención de la auditoría cambiada por %s: turnos=%s, textos=%s",
        admin.id,
        body.audit_days,
        body.prompts_days,
    )
    done = apply_retention(session)
    return ExpiredOut(turns=done.turns, prompts=done.prompts)
