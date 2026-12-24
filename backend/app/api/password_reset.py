"""Recuperar la contraseña por correo (docs/SEGURIDAD.md#recuperar-la-contraseña)."""

import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.db.session import get_session
from app.mail.sender import mail_enabled
from app.security.auth import Password
from app.security.password_reset import request_reset, reset_password, send_reset

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth/password", tags=["autenticación"])

SessionDep = Annotated[Session, Depends(get_session)]


class ForgotStatus(BaseModel):
    enabled: bool


class ForgotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=1, max_length=2048)
    new_password: Password


@router.get("/forgot", summary="Si se puede recuperar la contraseña por correo")
def forgot_status() -> ForgotStatus:
    return ForgotStatus(enabled=mail_enabled())


@router.post(
    "/forgot",
    status_code=202,
    summary="Envía un enlace para cambiar la contraseña, si ese correo tiene cuenta",
)
def forgot(body: ForgotRequest, tasks: BackgroundTasks, session: SessionDep) -> Response:
    """Responde 202 exista o no la cuenta: no revela qué correos están dados de alta."""
    if not mail_enabled():
        raise ApiError(409, "mail_not_configured", "Este servidor no envía correos")
    user_id = request_reset(session, body.email)
    if user_id is not None:
        tasks.add_task(send_reset, user_id)
    return Response(status_code=202, background=tasks)


@router.post("/reset", status_code=204, summary="Cambia la contraseña con el enlace del correo")
def reset(body: ResetRequest, session: SessionDep) -> Response:
    """Cierra todas las sesiones y no abre una nueva: al entrar se piden los dos pasos."""
    user_id = reset_password(session, body.token, body.new_password)
    logger.info("Contraseña de %s cambiada con un enlace de correo", user_id)
    return Response(status_code=204)
