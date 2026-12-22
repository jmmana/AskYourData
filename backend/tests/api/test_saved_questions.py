# ruff: noqa: F811
"""Guardar una pregunta ya respondida y volver a ejecutarla sin IA."""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.orchestrator import Orchestrator
from app.api import chat, saved_questions
from app.db.models import Datasource, Provider, QueryRun, SavedQuestion, SemanticModelVersion, User
from app.integrations.embed_sessions import Caller, get_caller
from app.main import app
from app.security.auth import get_current_user
from tests.api.test_chat_stream import (  # noqa: F401 (fixtures)
    ESTE_MES,
    SIN_PERIODO,
    Sse,
    _chat,
    _provider,
    client,
    datasource_id,
    factory,
    fixed_now,
    user_id,
)

URL = "/api/v1/saved-questions"


def _ask(client: TestClient, datasource_id: str, message: str, **extra: Any) -> Sse:
    response = _chat(client, datasource_id, message, **extra)
    assert response.status_code == 200, response.text
    return Sse(response.text)


def _save(client: TestClient, turn: Sse, name: str = "Ventas del mes") -> Any:
    started = turn.first("turn.started")
    body = {
        "conversation_id": started["conversation_id"],
        "message_id": started["turn_id"],
        "name": name,
    }
    return client.post(URL, json=body)


def _run(client: TestClient, datasource_id: str, saved_id: str, **extra: Any) -> Any:
    return _chat(client, datasource_id, "da igual", saved_question_id=saved_id, **extra)


def _without_providers(factory: sessionmaker[Session]) -> None:
    with factory() as session:
        for provider in session.scalars(select(Provider)):
            session.delete(provider)
        session.commit()


def test_se_guarda_tras_una_aclaracion_y_se_repite_sin_ia_con_el_periodo_al_dia(
    client: TestClient,
    factory: sessionmaker[Session],
    datasource_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _provider(factory, "aclara", SIN_PERIODO, "Vendiste.", default=True)
    asked = _ask(client, datasource_id, "¿Cuánto vendí?")
    assert _save(client, asked).status_code == 409  # una aclaración no es una respuesta
    conversation = asked.first("turn.started")["conversation_id"]
    turn = _ask(client, datasource_id, "Este mes", conversation_id=conversation)

    saved = _save(client, turn)
    assert saved.status_code == 201
    assert saved.json()["name"] == "Ventas del mes" and saved.json()["kind"] == "metric"
    assert [q["id"] for q in client.get(URL).json()] == [saved.json()["id"]]

    # Sin ningún proveedor de IA, y en el mes siguiente: «este mes» cambia.
    _without_providers(factory)
    december = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
    monkeypatch.setattr(Orchestrator, "now", lambda self: december)
    again = Sse(_run(client, datasource_id, saved.json()["id"]).text)

    assert "error" not in again.types and "clarification" not in again.types
    assert again.first("sql")["period"]["start"] == "2026-12-01"
    assert turn.first("sql")["period"]["start"] == "2026-11-01"
    assert again.first("turn.completed")["usage"]["tokens_in"] == 0
    assert again.first("answer")["text"]
    # Abre su propia conversación, con el nombre de la pregunta, y queda en la auditoría.
    opened = again.first("turn.started")["conversation_id"]
    detail = client.get(f"/api/v1/conversations/{opened}").json()
    assert detail["title"] == "Ventas del mes"
    assert detail["messages"][0]["content"] == "Ventas del mes"
    with factory() as session:
        run = session.scalars(select(QueryRun).order_by(QueryRun.created_at.desc())).first()
        assert run is not None and run.status == "ok" and run.provider_id is None


def test_una_consulta_a_la_medida_guarda_el_sql_reparado(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str
) -> None:
    bad = {"intent": "sql", "sql": "SELECT no_existe FROM facturas"}
    good = "SELECT COUNT(*) AS n FROM sucursales"
    _provider(factory, "ia", bad, good, "Hay 6.", default=True)
    saved = _save(client, _ask(client, datasource_id, "¿Cuántas sucursales hay?"))
    assert saved.json()["kind"] == "sql"

    _without_providers(factory)
    again = Sse(_run(client, datasource_id, saved.json()["id"]).text)
    assert again.first("result")["rows"] == [[6]]


def test_se_ejecuta_con_los_permisos_del_momento(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str
) -> None:
    _provider(factory, "ia", ESTE_MES, "Listo.", default=True)
    turn = _ask(client, datasource_id, "¿Cuánto vendí este mes?")
    saved = _save(client, turn).json()

    limited = {"role": "gerente_sucursal", "attributes": {"sucursales": [1]}}
    again = Sse(_run(client, datasource_id, saved["id"], view_as=limited).text)

    assert again.first("result")["rows"][0][0] < turn.first("result")["rows"][0][0]


def test_si_la_metrica_ya_no_existe_lo_dice_sin_llamar_a_la_ia(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str
) -> None:
    _provider(factory, "ia", ESTE_MES, "Listo.", default=True)
    saved = _save(client, _ask(client, datasource_id, "¿Cuánto vendí este mes?")).json()
    with factory() as session:
        version = session.scalars(select(SemanticModelVersion)).one()
        model = dict(version.model)
        model["metrics"] = [m for m in model["metrics"] if m["name"] != "ventas_netas"]
        for table in model["summary_tables"]:
            table["metrics"].pop("ventas_netas")
        session.add(
            SemanticModelVersion(datasource_id=version.datasource_id, version=2, model=model)
        )
        session.commit()

    again = Sse(_run(client, datasource_id, saved["id"]).text)
    assert again.first("error")["code"] == "invalid_plan"
    assert "ventas_netas" in again.first("error")["message"]
    assert again.first("turn.completed")["usage"]["tokens_in"] == 0


def test_nadie_ve_ejecuta_ni_borra_las_de_otro(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str
) -> None:
    _provider(factory, "ia", ESTE_MES, "Listo.", default=True)
    turn = _ask(client, datasource_id, "¿Cuánto vendí este mes?")
    saved = _save(client, turn).json()
    with factory() as session:
        other = User(email="otro@b.co", password_hash="x", is_admin=True)
        session.add(other)
        session.commit()
    app.dependency_overrides[get_current_user] = lambda: other
    app.dependency_overrides[get_caller] = lambda: Caller(user=other)
    app.dependency_overrides[chat.get_stream_caller] = lambda: Caller(user=other)

    assert client.get(URL).json() == []
    assert _save(client, turn).status_code == 404
    assert _run(client, datasource_id, saved["id"]).status_code == 404
    assert client.delete(f"{URL}/{saved['id']}").status_code == 404


def test_borrar_tope_y_nombre_vacio(
    client: TestClient,
    factory: sessionmaker[Session],
    datasource_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _provider(factory, "ia", ESTE_MES, "Listo.", default=True)
    turn = _ask(client, datasource_id, "¿Cuánto vendí este mes?")
    monkeypatch.setattr(saved_questions, "MAX_SAVED", 1)

    assert _save(client, turn, "   ").status_code == 422
    saved = _save(client, turn).json()
    assert _save(client, turn).json()["error"]["code"] == "saved_question_limit"
    assert client.delete(f"{URL}/{saved['id']}").status_code == 204
    assert _run(client, datasource_id, saved["id"]).status_code == 404
    with factory() as session:
        assert session.scalars(select(SavedQuestion)).all() == []


def test_una_pregunta_de_otra_fuente_responde_409(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str, user_id: uuid.UUID
) -> None:
    with factory() as session:
        other = Datasource(name="Otra", dialect="sqlite", url_encrypted=b"x")
        session.add(other)
        session.flush()
        saved = SavedQuestion(user_id=user_id, datasource_id=other.id, name="x", plan={**ESTE_MES})
        session.add(saved)
        session.commit()
        saved_id = str(saved.id)

    assert _run(client, datasource_id, saved_id).status_code == 409
