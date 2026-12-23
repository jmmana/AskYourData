"""Verificación en dos pasos (docs/SEGURIDAD.md#verificación-en-dos-pasos)."""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.db.models import TwoFactor, User
from app.db.session import get_session
from app.security import two_factor
from app.security.auth import LoginThrottle, confirm_password, get_current_user, get_throttle

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth/two-factor", tags=["autenticación"])
# Se incluye con `require_admin` en `main.py`.
admin_router = APIRouter(prefix="/two-factor", tags=["usuarios"])

SessionDep = Annotated[Session, Depends(get_session)]
CurrentUser = Annotated[User, Depends(get_current_user)]
ThrottleDep = Annotated[LoginThrottle, Depends(get_throttle)]
Code = Annotated[str, Field(min_length=1, max_length=32)]


class TwoFactorStatus(BaseModel):
    enabled: bool
    recovery_codes_left: int


class TwoFactorStart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str


class TwoFactorEnrollment(BaseModel):
    secret: str
    uri: str


class TwoFactorCode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: Code


class TwoFactorDisable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str
    code: Code


class RecoveryCodes(BaseModel):
    recovery_codes: list[str]


@router.get("", summary="Si la cuenta propia pide un segundo paso")
def get_status(user: CurrentUser, session: SessionDep) -> TwoFactorStatus:
    return TwoFactorStatus(
        enabled=two_factor.is_enabled(session, user),
        recovery_codes_left=two_factor.recovery_left(session, user),
    )


@router.post("/start", summary="Secreto para la app autenticadora; aún no activa nada")
def start(
    body: TwoFactorStart, user: CurrentUser, session: SessionDep, throttle: ThrottleDep
) -> TwoFactorEnrollment:
    confirm_password(session, throttle, user, body.password)
    enrollment = two_factor.start(session, user)
    return TwoFactorEnrollment(secret=enrollment.secret, uri=enrollment.uri)


@router.post("/enable", summary="Activa los dos pasos con el primer código")
def enable(
    body: TwoFactorCode, user: CurrentUser, session: SessionDep, throttle: ThrottleDep
) -> RecoveryCodes:
    codes = two_factor.enable(session, throttle, user, body.code)
    logger.info("Verificación en dos pasos activada por %s", user.id)
    return RecoveryCodes(recovery_codes=codes)


@router.post("/disable", status_code=204, summary="Quita los dos pasos de la cuenta propia")
def disable(
    body: TwoFactorDisable, user: CurrentUser, session: SessionDep, throttle: ThrottleDep
) -> Response:
    confirm_password(session, throttle, user, body.password)
    two_factor.disable(session, throttle, user, body.code)
    logger.info("Verificación en dos pasos quitada por %s", user.id)
    return Response(status_code=204)


@admin_router.get("", summary="Usuarios con la verificación en dos pasos activa")
def list_enabled(session: SessionDep) -> list[uuid.UUID]:
    return list(session.scalars(select(TwoFactor.user_id).where(TwoFactor.enabled.is_(True))))


@admin_router.delete(
    "/{user_id}", status_code=204, summary="Quita los dos pasos a quien perdió su teléfono"
)
def reset(user_id: uuid.UUID, admin: CurrentUser, session: SessionDep) -> Response:
    user = session.get(User, user_id)
    if user is None:
        raise ApiError(404, "user_not_found", "El usuario no existe")
    if user.id == admin.id:
        # Con una sesión robada bastaría para quitarse la protección a sí misma.
        raise ApiError(409, "self_reset", "Los tuyos se quitan con tu contraseña y un código")
    two_factor.remove(session, user)
    logger.info("Verificación en dos pasos de %s quitada por %s", user.id, admin.id)
    return Response(status_code=204)
