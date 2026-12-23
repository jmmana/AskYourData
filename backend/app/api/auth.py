"""Endpoints de autenticación: login, refresco y cierre de sesión."""

import os
import uuid
from typing import Annotated

from fastapi import APIRouter, Cookie, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_session
from app.security import two_factor
from app.security.auth import (
    ACCESS_TTL,
    REFRESH_TTL,
    AuthError,
    LoginThrottle,
    Password,
    authenticate,
    change_password,
    create_access_token,
    create_refresh_token,
    get_current_user,
    get_throttle,
    open_session,
    revoke_session,
    user_from_token,
)

router = APIRouter(prefix="/auth", tags=["autenticación"])

REFRESH_COOKIE = "askyourdata_refresh"
REFRESH_COOKIE_PATH = "/api/v1/auth"


class LoginRequest(BaseModel):
    email: str
    password: str
    # De la app autenticadora o de recuperación. Solo si la cuenta usa dos pasos.
    code: str | None = Field(default=None, max_length=32)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str
    new_password: Password


class UserInfo(BaseModel):
    id: uuid.UUID
    email: str
    is_admin: bool


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserInfo


def _user_info(user: User) -> UserInfo:
    return UserInfo(id=user.id, email=user.email, is_admin=user.is_admin)


def cookie_secure() -> bool:
    value = os.environ.get("ASKYOURDATA_COOKIE_SECURE", "true").lower()
    return value not in ("0", "false", "no")


def set_refresh_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        REFRESH_COOKIE,
        token,
        max_age=int(REFRESH_TTL.total_seconds()),
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        secure=cookie_secure(),
        samesite="strict",
    )


def _token_response(user: User, access_token: str) -> TokenResponse:
    return TokenResponse(
        access_token=access_token,
        expires_in=int(ACCESS_TTL.total_seconds()),
        user=_user_info(user),
    )


@router.post("/login", summary="Correo y contraseña → JWT y cookie de refresco")
def login_endpoint(
    body: LoginRequest,
    response: Response,
    session: Annotated[Session, Depends(get_session)],
    throttle: Annotated[LoginThrottle, Depends(get_throttle)],
) -> TokenResponse:
    user = authenticate(session, throttle, body.email, body.password)
    two_factor.check_login(session, throttle, user, body.code)
    result = open_session(user)
    set_refresh_cookie(response, result.refresh_token)
    return _token_response(result.user, result.access_token)


@router.post("/refresh", summary="Renueva el JWT con la cookie de refresco")
def refresh_endpoint(
    response: Response,
    session: Annotated[Session, Depends(get_session)],
    refresh_token: Annotated[str | None, Cookie(alias=REFRESH_COOKIE)] = None,
) -> TokenResponse:
    if not refresh_token:
        raise AuthError(401, "not_authenticated", "No hay sesión activa.")
    user, session_id = user_from_token(session, refresh_token, "refresh")
    set_refresh_cookie(response, create_refresh_token(user.id, session_id, user.session_version))
    return _token_response(user, create_access_token(user.id, session_id, user.session_version))


@router.post("/logout", status_code=204, summary="Cierra la sesión borrando la cookie")
def logout_endpoint(
    request: Request, response: Response, session: Annotated[Session, Depends(get_session)]
) -> None:
    # Se lee de la petición y no como parámetro para no cambiar el contrato de la API.
    if token := request.cookies.get(REFRESH_COOKIE):
        revoke_session(session, token)
    response.delete_cookie(REFRESH_COOKIE, path=REFRESH_COOKIE_PATH)


@router.post("/password", summary="Cambia la contraseña propia y cierra las demás sesiones")
def password_endpoint(
    body: PasswordChange,
    response: Response,
    session: Annotated[Session, Depends(get_session)],
    throttle: Annotated[LoginThrottle, Depends(get_throttle)],
    user: Annotated[User, Depends(get_current_user)],
) -> TokenResponse:
    result = change_password(session, throttle, user, body.current_password, body.new_password)
    set_refresh_cookie(response, result.refresh_token)
    return _token_response(result.user, result.access_token)


@router.get("/me", summary="Usuario autenticado")
def me_endpoint(user: Annotated[User, Depends(get_current_user)]) -> UserInfo:
    return _user_info(user)
