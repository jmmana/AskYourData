"""Recuperar la contraseña por correo (docs/SEGURIDAD.md#recuperar-la-contraseña)."""

import re
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.db.models import Base, User
from app.db.session import get_session, make_engine
from app.main import API_PREFIX, create_app
from app.security import password_reset
from app.security.auth import create_access_token, create_token, hash_password
from app.settings.env import get_settings
from tests.mail.smtp_server import _Server, smtp_server

EMAIL, OLD, NEW = "ana@example.com", "clave-ana-1", "clave-nueva-1"
URL = f"{API_PREFIX}/auth/password"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    monkeypatch.setenv("ASKYOURDATA_SECRET_KEY", "llave-de-prueba-" + "x" * 32)
    monkeypatch.setenv("ASKYOURDATA_COOKIE_SECURE", "false")
    with smtp_server() as running:
        monkeypatch.setenv("ASKYOURDATA_SMTP_HOST", "127.0.0.1")
        monkeypatch.setenv("ASKYOURDATA_SMTP_PORT", str(running.port))
        monkeypatch.setenv("ASKYOURDATA_SMTP_SECURITY", "none")
        monkeypatch.setenv("ASKYOURDATA_MAIL_FROM", "avisos@example.com")
        monkeypatch.setenv("ASKYOURDATA_PUBLIC_URL", "https://datos.example.com/")
        get_settings.cache_clear()
        yield running
    get_settings.cache_clear()


@pytest.fixture
def engine(tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    eng = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(eng)
    with Session(eng) as session:
        session.add(User(email=EMAIL, password_hash=hash_password(OLD)))
        session.commit()
    monkeypatch.setattr(password_reset, "get_engine", lambda: eng)
    yield eng
    eng.dispose()


@pytest.fixture
def client(engine: Engine) -> TestClient:
    application = create_app()

    def _session() -> Iterator[Session]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    application.dependency_overrides[get_session] = _session
    return TestClient(application)


def _forgot(client: TestClient, email: str = EMAIL) -> Response:
    return client.post(f"{URL}/forgot", json={"email": email})


def _token(server: _Server) -> str:
    body = server.messages[-1].get_body(("plain",))
    assert body is not None
    found = re.search(r"https://datos\.example\.com/restablecer#(\S+)", body.get_content())
    assert found
    return found[1]


def _reset(client: TestClient, token: str, password: str = NEW) -> Response:
    return client.post(f"{URL}/reset", json={"token": token, "new_password": password})


def _login(client: TestClient, password: str) -> Response:
    return client.post(f"{API_PREFIX}/auth/login", json={"email": EMAIL, "password": password})


def test_el_enlace_cambia_la_contrasena_una_sola_vez(client: TestClient, server: _Server) -> None:
    access = _login(client, OLD).json()["access_token"]
    assert _forgot(client, " ANA@example.com ").status_code == 202
    token = _token(server)

    assert _reset(client, token, "corta").status_code == 422
    assert _reset(client, token).status_code == 204

    assert _login(client, OLD).status_code == 401
    assert _login(client, NEW).status_code == 200
    me = client.get(f"{API_PREFIX}/auth/me", headers={"Authorization": f"Bearer {access}"})
    assert me.status_code == 401  # la sesión abierta se cerró
    again = _reset(client, token, "otra-clave-1")
    assert (again.status_code, again.json()["error"]["code"]) == (400, "invalid_reset_token")


def test_un_correo_sin_cuenta_responde_igual(client: TestClient, server: _Server) -> None:
    known, unknown = _forgot(client), _forgot(client, "nadie@example.com")
    assert (known.status_code, known.content) == (unknown.status_code, unknown.content)
    assert [m["To"] for m in server.messages] == [EMAIL]


def test_no_se_puede_llenar_el_buzon_de_otra_persona(client: TestClient, server: _Server) -> None:
    assert {_forgot(client).status_code for _ in range(6)} == {202}
    assert len(server.messages) == 3
    # Pedir enlaces no bloquea la entrada con la contraseña.
    assert _login(client, OLD).status_code == 200


def test_otros_tokens_y_los_vencidos_no_sirven(client: TestClient, engine: Engine) -> None:
    with Session(engine) as session:
        user = session.scalars(select(User)).one()
        expired = create_token(user.id, "reset", timedelta(seconds=-1), 0)
        access = create_access_token(user.id)
        reset = create_token(user.id, "reset", timedelta(minutes=5), 0)
    for token in (expired, access, "cualquiera"):
        assert _reset(client, token).status_code == 400
    # Y el del enlace no abre una sesión.
    me = client.get(f"{API_PREFIX}/auth/me", headers={"Authorization": f"Bearer {reset}"})
    assert me.status_code == 401


def test_si_el_correo_falla_responde_igual(client: TestClient, server: _Server) -> None:
    server.reject = True
    assert _forgot(client).status_code == 202


def test_sin_servidor_de_correo_no_se_ofrece(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.get(f"{URL}/forgot").json() == {"enabled": True}
    monkeypatch.delenv("ASKYOURDATA_SMTP_HOST")
    get_settings.cache_clear()
    assert client.get(f"{URL}/forgot").json() == {"enabled": False}
    assert _forgot(client).json()["error"]["code"] == "mail_not_configured"
