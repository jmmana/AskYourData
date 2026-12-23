"""Entrar con Google, Microsoft u otro proveedor OpenID Connect (docs/API.md)."""

import logging
from typing import Annotated

from fastapi import APIRouter, Cookie, Depends, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.auth import REFRESH_COOKIE_PATH, cookie_secure, set_refresh_cookie
from app.api.errors import ApiError
from app.db.session import get_session
from app.security import oidc
from app.security.auth import open_session
from app.settings.env import get_settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth/oidc", tags=["autenticación"])

FLOW_COOKIE = "askyourdata_oidc"
FLOW_COOKIE_PATH = f"{REFRESH_COOKIE_PATH}/oidc"


def get_providers() -> list[oidc.OidcProvider]:
    return oidc.configured_providers()


def get_public_url() -> str:
    return (get_settings().public_url or "").rstrip("/")


ProvidersDep = Annotated[list[oidc.OidcProvider], Depends(get_providers)]
PublicUrlDep = Annotated[str, Depends(get_public_url)]


class LoginProvider(BaseModel):
    id: str
    name: str


def _find(providers: list[oidc.OidcProvider], provider_id: str) -> oidc.OidcProvider:
    for provider in providers:
        if provider.id == provider_id:
            return provider
    raise ApiError(404, "login_provider_not_found", "Esa forma de entrar no está configurada")


def _redirect(url: str) -> RedirectResponse:
    # 303 y sin caché: ni la ida ni la vuelta se pueden repetir.
    return RedirectResponse(url, status_code=303, headers={"Cache-Control": "no-store"})


def _failed(provider_id: str, error: oidc.OidcError, public_url: str) -> RedirectResponse:
    logger.warning("Inicio de sesión con %s rechazado: %s (%s)", provider_id, error.code, error)
    response = _redirect(f"{public_url}/login?sso_error={error.code}")
    response.delete_cookie(FLOW_COOKIE, path=FLOW_COOKIE_PATH)
    return response


@router.get("", summary="Formas de entrar además del correo y la contraseña")
def list_login_providers(providers: ProvidersDep) -> list[LoginProvider]:
    return [LoginProvider(id=p.id, name=p.name) for p in providers]


@router.get(
    "/{provider_id}/start",
    status_code=303,
    response_class=RedirectResponse,
    summary="Lleva el navegador a la página de entrada del proveedor",
)
def start_login(
    provider_id: str, providers: ProvidersDep, public_url: PublicUrlDep
) -> RedirectResponse:
    provider = _find(providers, provider_id)
    try:
        started = oidc.start(provider, _callback_url(public_url, provider_id))
    except oidc.OidcError as error:
        return _failed(provider_id, error, public_url)
    response = _redirect(started.url)
    response.set_cookie(
        FLOW_COOKIE,
        started.flow,
        max_age=int(oidc.FLOW_TTL.total_seconds()),
        path=FLOW_COOKIE_PATH,
        httponly=True,
        secure=cookie_secure(),
        samesite="lax",  # la vuelta llega desde el sitio del proveedor
    )
    return response


@router.get(
    "/{provider_id}/callback",
    status_code=303,
    response_class=RedirectResponse,
    summary="Vuelta del proveedor: abre la sesión y lleva a la aplicación",
)
def finish_login(
    provider_id: str,
    request: Request,
    providers: ProvidersDep,
    public_url: PublicUrlDep,
    session: Annotated[Session, Depends(get_session)],
    flow: Annotated[str | None, Cookie(alias=FLOW_COOKIE, include_in_schema=False)] = None,
) -> RedirectResponse:
    provider = _find(providers, provider_id)
    query = request.query_params
    try:
        if query.get("error") or not query.get("code"):
            # `access_denied`: la persona canceló en la página del proveedor.
            code = "sso_cancelled" if query.get("error") == "access_denied" else "sso_failed"
            raise oidc.OidcError(code, "el proveedor no devolvió un código")
        claims = oidc.finish(
            provider,
            _callback_url(public_url, provider_id),
            flow=flow,
            state=query.get("state", ""),
            code=query["code"],
        )
        user = oidc.user_for(session, provider, claims)
    except oidc.OidcError as error:
        return _failed(provider_id, error, public_url)
    response = _redirect(f"{public_url}/")
    response.delete_cookie(FLOW_COOKIE, path=FLOW_COOKIE_PATH)
    set_refresh_cookie(response, open_session(user).refresh_token)
    return response


def _callback_url(public_url: str, provider_id: str) -> str:
    return f"{public_url}{FLOW_COOKIE_PATH}/{provider_id}/callback"
