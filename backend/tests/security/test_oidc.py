"""Entrar con Google o Microsoft, contra un proveedor simulado con firmas reales."""

import json
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.api.oidc import FLOW_COOKIE, get_providers, get_public_url
from app.db.models import Base, User, UserIdentity
from app.db.session import get_session, make_engine
from app.main import API_PREFIX, create_app
from app.security import oidc
from app.settings.env import Settings

URL = f"{API_PREFIX}/auth/oidc"
APP = "http://testserver"
GOOGLE = oidc.OidcProvider("google", "Google", "https://idp.test", "cliente", "secreto")
MICROSOFT = oidc.OidcProvider(
    "microsoft",
    "Microsoft",
    "https://ms.test/v2.0",
    "cliente",
    "secreto",
    email_claim="preferred_username",
    needs_verified_email=False,
)
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeProvider:
    """Responde como el proveedor. `claims` cambia el token que entrega."""

    def __init__(self) -> None:
        self.claims: dict[str, Any] = {
            "sub": "g-1",
            "email": "Ana@Example.com",
            "email_verified": True,
        }
        self.key = KEY
        self.exchanges: list[dict[str, str]] = []
        self.nonce = ""
        self.discoveries = 0

    def get(self, url: str, **_: Any) -> httpx.Response:
        issuer = url.removesuffix("/.well-known/openid-configuration")
        if issuer != url:
            self.discoveries += 1
            body: dict[str, Any] = {
                "issuer": issuer,
                "authorization_endpoint": f"{issuer}/auth",
                "token_endpoint": f"{issuer}/token",
                "jwks_uri": f"{issuer}/keys",
            }
        else:
            jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))
            body = {"keys": [{**jwk, "kid": "k1", "alg": "RS256", "use": "sig"}]}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    def post(self, url: str, data: dict[str, str], **_: Any) -> httpx.Response:
        self.exchanges.append(data)
        now = int(time.time())
        base = {
            "iss": url.removesuffix("/token"),
            "aud": "cliente",
            "iat": now,
            "exp": now + 300,
            "nonce": self.nonce,
        }
        token = jwt.encode(base | self.claims, self.key, algorithm="RS256", headers={"kid": "k1"})
        return httpx.Response(200, json={"id_token": token}, request=httpx.Request("POST", url))


@pytest.fixture
def idp(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    monkeypatch.setenv("ASKYOURDATA_SECRET_KEY", "llave-de-prueba-" + "x" * 32)
    monkeypatch.setenv("ASKYOURDATA_COOKIE_SECURE", "false")
    fake = FakeProvider()
    monkeypatch.setattr(oidc.httpx, "get", fake.get)
    monkeypatch.setattr(oidc.httpx, "post", fake.post)
    monkeypatch.setattr(oidc, "_discovered", {})
    return fake


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    eng = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(eng)
    with Session(eng) as session:
        for name in ("ana", "luis"):
            session.add(User(email=f"{name}@example.com", password_hash="x", is_admin=False))
        session.commit()
    yield eng
    eng.dispose()


@pytest.fixture
def client(engine: Engine, idp: FakeProvider) -> TestClient:
    application = create_app()

    def _session() -> Iterator[Session]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    application.dependency_overrides[get_session] = _session
    application.dependency_overrides[get_providers] = lambda: [GOOGLE, MICROSOFT]
    application.dependency_overrides[get_public_url] = lambda: APP
    return TestClient(application, base_url=APP, follow_redirects=False)


def _start(client: TestClient, idp: FakeProvider, provider: str = "google") -> dict[str, str]:
    response = client.get(f"{URL}/{provider}/start")
    assert response.status_code == 303
    query = {k: v[0] for k, v in parse_qs(urlsplit(response.headers["location"]).query).items()}
    idp.nonce = query["nonce"]
    return query


def _enter(client: TestClient, idp: FakeProvider, provider: str = "google", **query: str) -> str:
    """Hace la ida y la vuelta; devuelve a dónde lleva."""
    params = {"state": _start(client, idp, provider)["state"], "code": "c0"} | query
    response = client.get(f"{URL}/{provider}/callback", params=params)
    assert response.status_code == 303
    return response.headers["location"].removeprefix(APP)


def _whoami(client: TestClient) -> str | None:
    response = client.post(f"{API_PREFIX}/auth/refresh")
    return response.json()["user"]["email"] if response.status_code == 200 else None


def test_entra_con_su_correo_y_abre_la_sesion(client: TestClient, idp: FakeProvider) -> None:
    assert client.get(URL).json() == [
        {"id": "google", "name": "Google"},
        {"id": "microsoft", "name": "Microsoft"},
    ]
    query = _start(client, idp)
    assert query["redirect_uri"] == f"{APP}{URL}/google/callback"
    assert query["code_challenge_method"] == "S256" and "secreto" not in str(query)

    assert _enter(client, idp) == "/"
    assert _whoami(client) == "ana@example.com"
    assert idp.exchanges[0]["code_verifier"] and idp.exchanges[0]["client_secret"] == "secreto"
    assert idp.discoveries == 1  # dos visitas, una sola consulta al proveedor


def test_despues_manda_la_cuenta_y_no_el_correo(
    client: TestClient, idp: FakeProvider, engine: Engine
) -> None:
    _enter(client, idp)
    # La misma cuenta con otro correo sigue siendo Ana.
    idp.claims["email"] = "luis@example.com"
    assert _enter(client, idp) == "/"
    assert _whoami(client) == "ana@example.com"
    # Otra cuenta que ahora tiene el correo de Ana no entra como Ana.
    client.cookies.clear()
    idp.claims.update(sub="g-2", email="ana@example.com")
    assert _enter(client, idp) == "/login?sso_error=sso_no_account"
    assert _whoami(client) is None
    with Session(engine) as session:
        assert [i.subject for i in session.scalars(select(UserIdentity))] == ["g-1"]


@pytest.mark.parametrize(
    ("claims", "error"),
    [
        ({"email": "nadie@example.com"}, "sso_no_account"),
        ({"email": None}, "sso_no_account"),
        ({"email_verified": False}, "sso_unverified"),
        ({"email_verified": "true"}, "sso_unverified"),
        ({"aud": "otra-aplicacion"}, "sso_failed"),
        ({"iss": "https://otro.test"}, "sso_failed"),
        ({"exp": 1}, "sso_failed"),
        ({"nonce": "de-otra-sesion"}, "sso_failed"),
    ],
)
def test_no_entra_con_un_token_que_no_sirve(
    client: TestClient, idp: FakeProvider, claims: dict[str, Any], error: str
) -> None:
    idp.claims.update(claims)
    assert _enter(client, idp) == f"/login?sso_error={error}"
    assert _whoami(client) is None


def test_no_entra_con_un_token_firmado_por_otro(client: TestClient, idp: FakeProvider) -> None:
    idp.key = OTHER_KEY
    assert _enter(client, idp) == "/login?sso_error=sso_failed"
    assert _whoami(client) is None


def test_la_vuelta_debe_ser_del_mismo_navegador_y_proveedor(
    client: TestClient, idp: FakeProvider
) -> None:
    assert _enter(client, idp, state="inventado") == "/login?sso_error=sso_expired"
    state = _start(client, idp)["state"]
    crossed = client.get(f"{URL}/microsoft/callback", params={"state": state, "code": "c"})
    assert crossed.headers["location"].endswith("sso_expired")
    state = _start(client, idp)["state"]
    client.cookies.delete(FLOW_COOKIE)
    without = client.get(f"{URL}/google/callback", params={"state": state, "code": "c"})
    assert without.headers["location"].endswith("sso_expired")
    assert idp.exchanges == []  # el código no se llega a canjear
    assert _whoami(client) is None


def test_cancelar_en_el_proveedor_vuelve_a_la_entrada(
    client: TestClient, idp: FakeProvider
) -> None:
    assert _enter(client, idp, error="access_denied") == "/login?sso_error=sso_cancelled"


def test_microsoft_usa_el_nombre_de_inicio_de_sesion(client: TestClient, idp: FakeProvider) -> None:
    # El campo `email` de Microsoft lo puede escribir cualquiera: no cuenta.
    idp.claims = {"sub": "m-1", "email": "luis@example.com", "preferred_username": "x@y.co"}
    assert _enter(client, idp, "microsoft") == "/login?sso_error=sso_no_account"
    idp.claims["preferred_username"] = "Ana@Example.com"
    assert _enter(client, idp, "microsoft") == "/"
    assert _whoami(client) == "ana@example.com"


def test_un_proveedor_sin_configurar_no_existe(client: TestClient) -> None:
    assert client.get(f"{URL}/apple/start").status_code == 404


def test_configuracion(monkeypatch: pytest.MonkeyPatch) -> None:
    assert oidc.configured_providers(Settings()) == []
    monkeypatch.setenv("ASKYOURDATA_OIDC_GOOGLE_CLIENT_ID", "g")
    with pytest.raises(ValidationError, match="ASKYOURDATA_OIDC_GOOGLE_CLIENT_SECRET"):
        Settings()
    monkeypatch.setenv("ASKYOURDATA_OIDC_GOOGLE_CLIENT_SECRET", "secreto-de-google")
    with pytest.raises(ValidationError, match="ASKYOURDATA_PUBLIC_URL") as error:
        Settings()
    assert "secreto-de-google" not in str(error.value)
    monkeypatch.setenv("ASKYOURDATA_PUBLIC_URL", "https://datos.example.com")
    tenant = str(uuid.uuid4())
    monkeypatch.setenv("ASKYOURDATA_OIDC_MICROSOFT_TENANT_ID", tenant)
    monkeypatch.setenv("ASKYOURDATA_OIDC_MICROSOFT_CLIENT_ID", "m")
    monkeypatch.setenv("ASKYOURDATA_OIDC_MICROSOFT_CLIENT_SECRET", "s")
    google, microsoft = oidc.configured_providers(Settings())
    assert (google.id, microsoft.id) == ("google", "microsoft")
    assert tenant in microsoft.issuer
    # `common` aceptaría cuentas de cualquier organización.
    monkeypatch.setenv("ASKYOURDATA_OIDC_MICROSOFT_TENANT_ID", "common")
    with pytest.raises(ValidationError):
        Settings()
