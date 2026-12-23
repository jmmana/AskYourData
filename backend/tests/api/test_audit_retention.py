"""Quien administra elige cuánto se guarda la auditoría; sin elegir nada, no se borra nada."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.audit import retention
from app.audit.retention import Retention, apply_retention, save_retention
from app.db.models import Base, Conversation, Datasource, Message, QueryRun, User
from app.db.session import get_session, make_engine
from app.main import app
from app.security.auth import get_current_user

URL = "/api/v1/audit/retention"
AGES = (1, 40, 100, 400)


@pytest.fixture
def factory(tmp_path: Path) -> Iterator[sessionmaker[Session]]:
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        datasource = Datasource(name="ventas", dialect="sqlite", url_encrypted=b"x")
        session.add(datasource)
        session.flush()
        for age in AGES:
            conversation = Conversation(datasource_id=datasource.id)
            session.add(conversation)
            session.flush()
            message = Message(conversation_id=conversation.id, role="assistant", content="Hola")
            session.add(message)
            session.flush()
            session.add(
                QueryRun(
                    message_id=message.id,
                    origin="catalog",
                    status="ok",
                    question=str(age),
                    prompts=[{"task": "planner", "messages": []}],
                    created_at=datetime.now(UTC) - timedelta(days=age),
                )
            )
        session.commit()
    yield factory
    engine.dispose()


@pytest.fixture
def user() -> User:
    return User(id=uuid.uuid4(), email="ana@example.com", password_hash="hash", is_admin=True)


@pytest.fixture
def client(factory: sessionmaker[Session], user: User) -> Iterator[TestClient]:
    def _session() -> Iterator[Session]:
        with factory() as session:
            yield session

    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[get_current_user] = lambda: user
    yield TestClient(app)
    app.dependency_overrides.clear()


def _kept(factory: sessionmaker[Session]) -> dict[str, bool]:
    """Edad de cada turno que queda → si conserva el texto enviado a la IA."""
    with factory() as session:
        rows = session.execute(select(QueryRun.question, QueryRun.prompts)).all()
    return {str(age): prompts is not None for age, prompts in rows}


def test_sin_elegir_nada_se_guarda_todo(client: TestClient, factory: sessionmaker[Session]) -> None:
    with factory() as session:
        assert apply_retention(session) == retention.Expired(0, 0)
    body = client.get(URL).json()
    assert (body["audit_days"], body["prompts_days"], body["total"]) == (None, None, len(AGES))
    assert _kept(factory) == {"1": True, "40": True, "100": True, "400": True}


def test_avisa_antes_y_borra_solo_lo_que_cumplio_el_plazo(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    body = {"audit_days": 180, "prompts_days": 30}
    expected = {"turns": 1, "prompts": 2}

    assert client.post(f"{URL}/preview", json=body).json() == expected
    assert len(_kept(factory)) == len(AGES)

    assert client.put(URL, json=body).json() == expected
    assert _kept(factory) == {"1": True, "40": False, "100": False}
    current = client.get(URL).json()
    assert (current["audit_days"], current["prompts_days"]) == (180, 30)
    assert client.put(URL, json=body).json() == {"turns": 0, "prompts": 0}
    with factory() as session:  # la conversación sigue ahí
        assert len(session.scalars(select(Message)).all()) == len(AGES)


def test_volver_a_guardar_siempre(client: TestClient, factory: sessionmaker[Session]) -> None:
    client.put(URL, json={"audit_days": 365, "prompts_days": None})
    client.put(URL, json={"audit_days": None, "prompts_days": None})
    with factory() as session:
        assert apply_retention(session, datetime.now(UTC) + timedelta(days=3650)).turns == 0


def test_borra_por_lotes(factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retention, "_BATCH", 1)
    with factory() as session:
        save_retention(session, Retention(audit_days=31))
        assert apply_retention(session).turns == 3


@pytest.mark.parametrize(
    "body",
    [
        {"audit_days": 30, "prompts_days": None},  # dejaría corto el presupuesto mensual
        {"audit_days": 0, "prompts_days": None},
        {"audit_days": None, "prompts_days": 0},
        {"audit_days": 99999, "prompts_days": None},
        {"audit_days": 90},
    ],
)
def test_plazos_que_no_valen(
    client: TestClient, factory: sessionmaker[Session], body: dict[str, int | None]
) -> None:
    assert client.put(URL, json=body).status_code == 422
    assert client.post(f"{URL}/preview", json=body).status_code == 422
    assert len(_kept(factory)) == len(AGES)


def test_solo_quien_administra(client: TestClient, user: User) -> None:
    user.is_admin = False
    body = {"audit_days": None, "prompts_days": None}
    assert client.get(URL).status_code == 403
    assert client.post(f"{URL}/preview", json=body).status_code == 403
    assert client.put(URL, json=body).status_code == 403
