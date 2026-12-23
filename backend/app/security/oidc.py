"""Entrar con Google, Microsoft u otro proveedor OpenID Connect (docs/SEGURIDAD.md).

Flujo de código de autorización con PKCE, `state` y `nonce`. No crea usuarios: solo entra quien un
administrador ya dio de alta, y siempre con los permisos que tenga aquí.
"""

import base64
import hashlib
import logging
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import User, UserIdentity
from app.security.auth import ALGORITHM, get_secret_key, normalize_email
from app.settings.env import Settings, get_settings

logger = logging.getLogger(__name__)

FLOW_TTL = timedelta(minutes=10)
DISCOVERY_TTL_SECONDS = 3600
TIMEOUT_SECONDS = 10
# Solo firmas asimétricas: con HS256 el secreto de cliente serviría para fabricar un token.
ID_TOKEN_ALGORITHMS = ["RS256", "RS384", "RS512", "PS256", "ES256", "ES384"]


class OidcError(Exception):
    """`code` llega a la pantalla de entrada; el detalle queda solo en el registro."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class OidcProvider:
    id: str
    name: str
    issuer: str
    client_id: str
    client_secret: str = field(repr=False)
    # Dato del token que identifica a la persona la primera vez.
    email_claim: str = "email"
    # Microsoft no envía `email_verified`: se usa el nombre de inicio de sesión, que solo puede
    # estar en un dominio verificado por la organización configurada.
    needs_verified_email: bool = True


def configured_providers(settings: Settings | None = None) -> list[OidcProvider]:
    s = settings or get_settings()
    found = []
    if s.oidc_google_client_id and s.oidc_google_client_secret:
        found.append(
            OidcProvider(
                "google",
                "Google",
                "https://accounts.google.com",
                s.oidc_google_client_id,
                s.oidc_google_client_secret.get_secret_value(),
            )
        )
    if s.oidc_microsoft_tenant_id and s.oidc_microsoft_client_id and s.oidc_microsoft_client_secret:
        found.append(
            OidcProvider(
                "microsoft",
                "Microsoft",
                f"https://login.microsoftonline.com/{s.oidc_microsoft_tenant_id}/v2.0",
                s.oidc_microsoft_client_id,
                s.oidc_microsoft_client_secret.get_secret_value(),
                email_claim="preferred_username",
                needs_verified_email=False,
            )
        )
    if s.oidc_issuer and s.oidc_client_id and s.oidc_client_secret:
        found.append(
            OidcProvider(
                "oidc",
                s.oidc_name,
                s.oidc_issuer,
                s.oidc_client_id,
                s.oidc_client_secret.get_secret_value(),
            )
        )
    return found


# --- Proveedor --------------------------------------------------------------------------------

_discovered: dict[str, tuple[float, dict[str, Any]]] = {}


def _get_json(url: str) -> dict[str, Any]:
    response = httpx.get(url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("se esperaba un objeto JSON")
    return data


def _discover(provider: OidcProvider) -> dict[str, Any]:
    """Direcciones del proveedor. En memoria una hora: `start` es pública y no debe provocar una
    petición externa por cada visita."""
    cached = _discovered.get(provider.issuer)
    if cached and cached[0] > time.monotonic():
        return cached[1]
    base = provider.issuer.rstrip("/")
    try:
        data = _get_json(f"{base}/.well-known/openid-configuration")
    except (httpx.HTTPError, ValueError) as exc:
        raise OidcError("sso_failed", f"no se pudo leer la configuración: {exc}") from exc
    if data.get("issuer") != provider.issuer:
        raise OidcError("sso_failed", f"el proveedor dice ser {data.get('issuer')!r}")
    for key in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        if not isinstance(data.get(key), str):
            raise OidcError("sso_failed", f"la configuración no trae {key}")
    _discovered[provider.issuer] = (time.monotonic() + DISCOVERY_TTL_SECONDS, data)
    return data


# --- Ida --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Start:
    url: str
    flow: str  # va en una cookie: liga la vuelta con el navegador que empezó


def start(provider: OidcProvider, redirect_uri: str) -> Start:
    endpoint = _discover(provider)["authorization_endpoint"]
    state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    query = {
        "response_type": "code",
        "client_id": provider.client_id,
        "redirect_uri": redirect_uri,
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge.rstrip(b"=").decode(),
        "code_challenge_method": "S256",
    }
    flow = jwt.encode(
        {
            "typ": "oidc",
            "provider": provider.id,
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "exp": datetime.now(UTC) + FLOW_TTL,
        },
        get_secret_key(),
        algorithm=ALGORITHM,
    )
    return Start(f"{endpoint}{'&' if '?' in endpoint else '?'}{urlencode(query)}", flow)


# --- Vuelta -----------------------------------------------------------------------------------


def finish(
    provider: OidcProvider, redirect_uri: str, *, flow: str | None, state: str, code: str
) -> Mapping[str, Any]:
    """Datos del token de identidad, ya comprobado: firma, emisor, destinatario y `nonce`."""
    try:
        started = jwt.decode(
            flow or "", get_secret_key(), algorithms=[ALGORITHM], options={"require": ["exp"]}
        )
    except jwt.InvalidTokenError as exc:
        raise OidcError("sso_expired", "sin cookie del inicio, o vencida") from exc
    if (
        started.get("typ") != "oidc"
        or started.get("provider") != provider.id
        or not secrets.compare_digest(str(started.get("state")).encode(), state.encode())
    ):
        raise OidcError("sso_expired", "la vuelta no corresponde a la ida")
    config = _discover(provider)
    try:
        response = httpx.post(
            config["token_endpoint"],
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": provider.client_id,
                "client_secret": provider.client_secret,
                "code_verifier": started["verifier"],
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        token = str(response.json()["id_token"])
        claims: dict[str, Any] = jwt.decode(
            token,
            _signing_key(config["jwks_uri"], token),
            algorithms=ID_TOKEN_ALGORITHMS,
            audience=provider.client_id,
            issuer=provider.issuer,
            leeway=60,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except (httpx.HTTPError, jwt.PyJWTError, ValueError, KeyError, TypeError) as exc:
        raise OidcError("sso_failed", f"token no válido: {type(exc).__name__}") from exc
    if not secrets.compare_digest(str(claims.get("nonce")).encode(), started["nonce"].encode()):
        raise OidcError("sso_failed", "el token es de otro inicio de sesión")
    return claims


def _signing_key(jwks_uri: str, token: str) -> jwt.PyJWK:
    kid = jwt.get_unverified_header(token).get("kid")
    keys = jwt.PyJWKSet.from_dict(_get_json(jwks_uri)).keys
    for key in keys:
        if key.key_id == kid:
            return key
    raise jwt.InvalidKeyError("el proveedor no publica la llave del token")


def user_for(session: Session, provider: OidcProvider, claims: Mapping[str, Any]) -> User:
    """El usuario de esa cuenta externa. La primera vez se busca por correo y queda ligada."""
    subject = str(claims["sub"])
    linked = session.scalar(
        select(User)
        .join(UserIdentity, UserIdentity.user_id == User.id)
        .where(UserIdentity.issuer == provider.issuer, UserIdentity.subject == subject)
    )
    if linked is not None:
        return linked
    if provider.needs_verified_email and claims.get("email_verified") is not True:
        raise OidcError("sso_unverified", "el proveedor no confirma el correo")
    email = normalize_email(str(claims.get(provider.email_claim) or ""))
    user = session.scalar(select(User).where(User.email == email)) if email else None
    if user is None:
        raise OidcError("sso_no_account", "no hay un usuario con ese correo")
    session.add(UserIdentity(issuer=provider.issuer, subject=subject, user_id=user.id))
    try:
        session.commit()
    except IntegrityError as exc:
        # El usuario ya entra con otra cuenta de este proveedor: el correo cambió de dueño.
        session.rollback()
        raise OidcError("sso_no_account", "el usuario ya está ligado a otra cuenta") from exc
    logger.info("Cuenta de %s ligada al usuario %s", provider.id, user.id)
    return user
