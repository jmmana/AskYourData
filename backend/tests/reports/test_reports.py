# ruff: noqa: F811
"""Recibir un tablero por correo: programarlo, enviarlo y dejar de recibirlo."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.orchestrator import Orchestrator
from app.db.models import (
    Conversation,
    Dashboard,
    Message,
    QueryRun,
    ReportSchedule,
    SavedQuestion,
    User,
)
from app.main import app
from app.reports import runner
from app.reports.panels import run_panel
from app.reports.render import render_text
from app.security.auth import get_current_user
from app.settings.env import get_settings
from tests.api.test_chat_stream import (  # noqa: F401 (fixtures)
    CIPHER,
    client,
    datasource_id,
    factory,
    fixed_now,
    user_id,
)
from tests.api.test_dashboards import (  # noqa: F401 (fixtures)
    URL,
    _create,
    _enter_as,
    _session_user,
    questions,
)
from tests.mail.smtp_server import _Server, smtp_server

DAILY = {"frequency": "daily", "hour": 8, "timezone": "America/Bogota"}


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    with smtp_server() as running:
        monkeypatch.setenv("ASKYOURDATA_SMTP_HOST", "127.0.0.1")
        monkeypatch.setenv("ASKYOURDATA_SMTP_PORT", str(running.port))
        monkeypatch.setenv("ASKYOURDATA_SMTP_SECURITY", "none")
        monkeypatch.setenv("ASKYOURDATA_MAIL_FROM", "avisos@example.com")
        monkeypatch.setenv("ASKYOURDATA_PUBLIC_URL", "https://datos.example.com")
        monkeypatch.setattr(runner, "get_cipher", lambda: CIPHER)
        get_settings.cache_clear()
        yield running
    get_settings.cache_clear()


@pytest.fixture
def engine(factory: sessionmaker[Session]) -> Engine:
    bound = factory.kw["bind"]
    assert isinstance(bound, Engine)
    return bound


def _board(client: TestClient, question_ids: list[str], **extra: Any) -> str:
    board = _create(client, "Diario", question_ids).json()["id"]
    if extra:
        client.patch(f"{URL}/{board}", json=extra)
    return f"{URL}/{board}/schedule"


def _row(factory: sessionmaker[Session]) -> ReportSchedule | None:
    with factory() as session:
        return session.scalar(select(ReportSchedule))


def test_programar_enviar_y_quitar(
    client: TestClient,
    factory: sessionmaker[Session],
    engine: Engine,
    server: _Server,
    questions: list[str],
) -> None:
    url = _board(client, questions[:2])
    assert client.get(url).json() == {"enabled": True, "email": "a@b.co", "schedule": None}
    assert client.post(f"{url}/send").status_code == 404

    saved = client.put(url, json=DAILY).json()["schedule"]
    assert saved["hour"] == 8 and saved["last_sent_at"] is None
    due = datetime.fromisoformat(saved["next_run_at"])
    assert due.hour == 13 and due > datetime.now(UTC)
    assert runner.run_due(engine) == 0 and server.messages == []  # aún no toca

    assert runner.run_due(engine, due) == 1
    assert runner.run_due(engine, due) == 0  # ya quedó para mañana
    [mail] = server.messages
    assert mail["To"] == "a@b.co" and mail["Subject"].startswith("Diario · ")
    body = mail.get_body(("html",))
    assert body is not None
    html = body.get_content()
    assert ">A</h2>" in html and ">B</h2>" in html and "Ventas netas" in html
    assert "SELECT" not in html
    row = _row(factory)
    assert row is not None and row.last_error is None
    assert row.last_sent_at == due and row.next_run_at == due + timedelta(days=1)

    # Queda en la auditoría, pero no en el historial ni con sus datos.
    with factory() as session:
        assert len(session.scalars(select(QueryRun)).all()) == 2
        assert all(c.hidden for c in session.scalars(select(Conversation)))
        answers = session.scalars(select(Message).where(Message.role == "assistant")).all()
        assert [(m.content, m.events) for m in answers] == [("", None)] * 2

    assert client.post(f"{url}/send").status_code == 202
    assert runner.run_due(engine) == 1 and len(server.messages) == 2

    assert client.delete(url).status_code == 204
    assert client.get(url).json()["schedule"] is None


def test_uno_compartido_llega_con_los_permisos_de_quien_lo_recibe(
    client: TestClient,
    factory: sessionmaker[Session],
    engine: Engine,
    server: _Server,
    questions: list[str],
    datasource_id: str,
) -> None:
    url = _board(client, questions[:1], shared=True)
    client.put(url, json=DAILY)
    _enter_as(factory, datasource_id, "gerente_sucursal", sucursales=[1])
    client.put(url, json=DAILY)
    later = datetime.now(UTC) + timedelta(days=2)
    assert runner.run_due(engine, later) == 2
    sent = {}
    for mail in server.messages:
        body = mail.get_body(("plain",))
        assert body is not None
        sent[mail["To"]] = body.get_content()
    assert set(sent) == {"a@b.co", "otro@b.co"}
    assert "Ventas netas" in sent["otro@b.co"]
    assert sent["otro@b.co"] != sent["a@b.co"]  # solo su sucursal

    # Al dejar de compartirlo no le llega más, y su envío se borra; el del dueño sigue.
    with factory() as session:
        for board in session.scalars(select(Dashboard)):
            board.shared = False
        session.commit()
    assert client.get(url).status_code == 404
    assert runner.run_due(engine, later + timedelta(days=2)) == 2
    assert [m["To"] for m in server.messages[2:]] == ["a@b.co"]
    with factory() as session:
        assert len(session.scalars(select(ReportSchedule)).all()) == 1


def test_un_fallo_queda_anotado_y_no_detiene_a_los_demas(
    client: TestClient,
    factory: sessionmaker[Session],
    engine: Engine,
    server: _Server,
    questions: list[str],
) -> None:
    url = _board(client, questions[:1])
    client.put(url, json=DAILY)
    client.post(f"{url}/send")
    server.reject = True
    assert runner.run_due(engine) == 1
    schedule = client.get(url).json()["schedule"]
    assert "servidor de correo" in schedule["last_error"] and schedule["last_sent_at"] is None

    server.reject = False
    empty = _board(client, [])
    client.put(empty, json=DAILY)
    client.post(f"{empty}/send")
    client.post(f"{url}/send")
    assert runner.run_due(engine) == 2
    assert client.get(empty).json()["schedule"]["last_error"] == "El tablero no tiene paneles"
    assert client.get(url).json()["schedule"]["last_error"] is None
    assert len(server.messages) == 1


def test_la_tabla_dice_que_metrica_es_y_de_cuando_aunque_el_rol_no_vea_el_sql(
    factory: sessionmaker[Session],
    questions: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Orchestrator, "_can_view_sql", lambda self: False)
    with factory() as session:
        saved = session.get(SavedQuestion, uuid.UUID(questions[0]))
        assert saved is not None
        saved.plan = {**saved.plan, "dimensions": ["sucursales.nombre"]}
        session.commit()
        user = session.scalars(select(User)).one()
        panel = run_panel(session, user, saved, CIPHER)
    assert panel.problem is None and panel.columns[-1] == "Ventas netas" and len(panel.rows) > 1
    assert "2026" in render_text("Diario", [panel], "https://x").split("\n")[2]


def test_dos_replicas_envian_uno(
    client: TestClient,
    factory: sessionmaker[Session],
    engine: Engine,
    server: _Server,
    questions: list[str],
) -> None:
    client.put(_board(client, questions[:1]), json=DAILY)
    now = datetime.now(UTC) + timedelta(days=2)
    with factory() as one, factory() as two:
        first, second = one.scalar(select(ReportSchedule)), two.scalar(select(ReportSchedule))
        assert first is not None and second is not None
        assert runner._claim(one, first, now) is True
        assert runner._claim(two, second, now) is False


@pytest.mark.parametrize(
    "change",
    [
        {"timezone": "Marte/Base"},
        {"timezone": "../etc/passwd"},
        {"hour": 24},
        {"frequency": "weekly", "day": 7},
        {"frequency": "monthly", "day": 0},
        {"to": "otra@example.com"},
    ],
)
def test_rechaza_lo_que_no_sirve(
    client: TestClient, server: _Server, questions: list[str], change: dict[str, Any]
) -> None:
    assert client.put(_board(client, questions[:1]), json=DAILY | change).status_code == 422


def test_ajeno_o_sin_correo_configurado(
    client: TestClient, factory: sessionmaker[Session], questions: list[str]
) -> None:
    url = _board(client, questions[:1])
    get_settings.cache_clear()
    assert client.get(url).json()["enabled"] is False
    assert client.put(url, json=DAILY).json()["error"]["code"] == "mail_not_configured"
    with factory() as session:
        other = User(id=uuid.uuid4(), email="otro@b.co", password_hash="x", is_admin=True)
        session.add(other)
        session.commit()
    app.dependency_overrides[get_current_user] = lambda: other
    assert client.get(url).status_code == 404
