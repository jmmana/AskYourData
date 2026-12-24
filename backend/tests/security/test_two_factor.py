"""Verificación en dos pasos (docs/SEGURIDAD.md#verificación-en-dos-pasos)."""

import base64
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.db.models import Base, TwoFactor, User
from app.db.session import get_session, make_engine
from app.main import API_PREFIX, create_app
from app.security import two_factor
from app.security.auth import hash_password
from app.security.crypto import get_cipher
from app.security.rotate import rotate_secrets

ADMIN = ("admin@example.com", "clave-admin-1")
USER = ("ana@example.com", "clave-ana-1")
URL = f"{API_PREFIX}/auth/two-factor"


class Clock:
    """Reloj de la prueba: cada código usado exige pasar al intervalo siguiente."""

    def __init__(self) -> None:
        self.now = time.time()

    def time(self) -> float:
        return self.now

    def next_code(self) -> None:
        self.now += two_factor.STEP_SECONDS


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(two_factor.time, "time", clock.time)
    return clock


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    monkeypatch.setenv("ASKYOURDATA_SECRET_KEY", "llave-de-prueba-" + "x" * 32)
    monkeypatch.setenv("ASKYOURDATA_COOKIE_SECURE", "false")
    eng = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(eng)
    with Session(eng) as session:
        session.add(User(email=ADMIN[0], password_hash=hash_password(ADMIN[1]), is_admin=True))
        session.add(User(email=USER[0], password_hash=hash_password(USER[1]), is_admin=False))
        session.commit()
    yield eng
    eng.dispose()


@pytest.fixture
def client(engine: Engine, clock: Clock) -> TestClient:
    application = create_app()

    def _session() -> Iterator[Session]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    application.dependency_overrides[get_session] = _session
    return TestClient(application)


def _login(client: TestClient, creds: tuple[str, str], code: str | None = None) -> Response:
    body = {"email": creds[0], "password": creds[1]}
    return client.post(f"{API_PREFIX}/auth/login", json=body | ({"code": code} if code else {}))


def _bearer(client: TestClient, creds: tuple[str, str]) -> dict[str, str]:
    return {"Authorization": f"Bearer {_login(client, creds).json()['access_token']}"}


def _code(secret: str, clock: Clock) -> str:
    return two_factor._totp(base64.b32decode(secret)).generate(int(clock.now)).decode()


def _error(response: Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def _enable(client: TestClient, clock: Clock) -> tuple[dict[str, str], str, list[str]]:
    headers = _bearer(client, USER)
    started = client.post(f"{URL}/start", json={"password": USER[1]}, headers=headers)
    assert started.status_code == 200
    secret = started.json()["secret"]
    enabled = client.post(f"{URL}/enable", json={"code": _code(secret, clock)}, headers=headers)
    assert enabled.status_code == 200
    clock.next_code()
    return headers, secret, enabled.json()["recovery_codes"]


def test_sin_activarla_se_entra_como_siempre(client: TestClient) -> None:
    headers = _bearer(client, USER)
    assert client.get(URL, headers=headers).json() == {"enabled": False, "recovery_codes_left": 0}


def test_empezar_exige_la_contrasena_y_no_activa_nada(client: TestClient) -> None:
    headers = _bearer(client, USER)
    wrong = client.post(f"{URL}/start", json={"password": "mala"}, headers=headers)
    assert _error(wrong) == (403, "wrong_password")

    started = client.post(f"{URL}/start", json={"password": USER[1]}, headers=headers).json()

    uri = urlparse(started["uri"])
    assert (uri.scheme, uri.netloc) == ("otpauth", "totp")
    assert parse_qs(uri.query)["secret"] == [started["secret"]]
    assert parse_qs(uri.query)["issuer"] == ["AskYourData"]
    assert _login(client, USER).status_code == 200


def test_activada_pide_el_codigo_despues_de_la_contrasena(client: TestClient, clock: Clock) -> None:
    headers, secret, recovery = _enable(client, clock)
    assert len(set(recovery)) == two_factor.RECOVERY_CODES
    status = client.get(URL, headers=headers).json()
    assert status == {"enabled": True, "recovery_codes_left": two_factor.RECOVERY_CODES}

    assert _error(_login(client, USER)) == (401, "two_factor_required")
    assert _error(_login(client, (USER[0], "mala"))) == (401, "invalid_credentials")
    code = _code(secret, clock)
    # Con la contraseña mal no se dice nada del código, aunque sea el correcto.
    assert _error(_login(client, (USER[0], "mala"), code)) == (401, "invalid_credentials")
    assert _login(client, USER, f"{code[:3]} {code[3:]}").status_code == 200
    # A los demás no les cambia nada.
    assert _login(client, ADMIN).status_code == 200


def test_un_codigo_no_sirve_dos_veces(client: TestClient, clock: Clock) -> None:
    _, secret, _ = _enable(client, clock)
    code = _code(secret, clock)
    assert _login(client, USER, code).status_code == 200
    assert _error(_login(client, USER, code)) == (401, "invalid_code")


def test_un_codigo_viejo_no_sirve(client: TestClient, clock: Clock) -> None:
    _, secret, _ = _enable(client, clock)
    code = _code(secret, clock)
    clock.now += 3 * two_factor.STEP_SECONDS
    assert _error(_login(client, USER, code)) == (401, "invalid_code")


def test_el_codigo_de_recuperacion_sirve_una_vez(client: TestClient, clock: Clock) -> None:
    headers, _, recovery = _enable(client, clock)
    assert _login(client, USER, recovery[0].upper().replace("-", " ")).status_code == 200
    assert _error(_login(client, USER, recovery[0])) == (401, "invalid_code")
    assert client.get(URL, headers=headers).json()["recovery_codes_left"] == len(recovery) - 1


def test_saber_la_contrasena_no_da_intentos_sin_limite(client: TestClient, clock: Clock) -> None:
    _, secret, _ = _enable(client, clock)
    # Acertar la contraseña borra sus propios intentos; los del código se cuentan aparte.
    for _ in range(5):
        assert _error(_login(client, USER, "000000x")) == (401, "invalid_code")
    assert _error(_login(client, USER, _code(secret, clock))) == (429, "too_many_attempts")


def test_quitarla_exige_contrasena_y_codigo(client: TestClient, clock: Clock) -> None:
    headers, secret, _ = _enable(client, clock)

    def disable(password: str, code: str) -> Response:
        body = {"password": password, "code": code}
        return client.post(f"{URL}/disable", json=body, headers=headers)

    assert _error(disable("mala", _code(secret, clock))) == (403, "wrong_password")
    assert _error(disable(USER[1], "nada")) == (403, "invalid_code")
    assert disable(USER[1], _code(secret, clock)).status_code == 204
    assert _login(client, USER).status_code == 200


def test_activa_no_se_puede_empezar_de_nuevo(client: TestClient, clock: Clock) -> None:
    headers, _, _ = _enable(client, clock)
    again = client.post(f"{URL}/start", json={"password": USER[1]}, headers=headers)
    assert _error(again) == (409, "two_factor_enabled")
    enable = client.post(f"{URL}/enable", json={"code": "123456"}, headers=headers)
    assert _error(enable) == (409, "two_factor_not_started")


def test_un_administrador_la_quita_a_otro_y_no_a_si_mismo(client: TestClient, clock: Clock) -> None:
    headers, _, _ = _enable(client, clock)
    admin = _bearer(client, ADMIN)
    me = client.get(f"{API_PREFIX}/auth/me", headers=admin).json()["id"]
    ana = client.get(f"{API_PREFIX}/auth/me", headers=headers).json()["id"]
    assert client.get(f"{API_PREFIX}/two-factor", headers=headers).status_code == 403
    assert client.get(f"{API_PREFIX}/two-factor", headers=admin).json() == [ana]
    own = client.delete(f"{API_PREFIX}/two-factor/{me}", headers=admin)
    assert _error(own) == (409, "self_reset")
    assert client.delete(f"{API_PREFIX}/two-factor/{ana}", headers=admin).status_code == 204
    assert _login(client, USER).status_code == 200


def test_en_la_base_queda_cifrada_y_se_rota(
    client: TestClient, clock: Clock, engine: Engine
) -> None:
    _, secret, recovery = _enable(client, clock)
    with Session(engine) as session:
        before = session.query(TwoFactor).one().data_encrypted
        assert secret.encode() not in before
        assert rotate_secrets(session, get_cipher()) == 1
        assert session.query(TwoFactor).one().data_encrypted != before
    assert _login(client, USER, recovery[1]).status_code == 200


def test_la_linea_de_comandos_la_quita(
    client: TestClient, clock: Clock, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable(client, clock)
    monkeypatch.setattr(two_factor, "get_engine", lambda: engine)
    assert two_factor.main(["nadie@example.com"]) == 1
    assert two_factor.main([USER[0]]) == 0
    assert _login(client, USER).status_code == 200
