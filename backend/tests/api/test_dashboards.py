# ruff: noqa: F811
"""Tableros: preguntas guardadas juntas, y sus paneles fuera del historial."""

import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.api import dashboards
from app.db.models import (
    DashboardItem,
    Datasource,
    Grant,
    Message,
    QueryRun,
    SavedQuestion,
    User,
)
from app.integrations.api_keys import Principal, get_principal
from app.main import app
from app.security.auth import get_current_user
from app.security.limits import ENV_TURNS_PER_MINUTE
from tests.api.test_chat_stream import (  # noqa: F401 (fixtures)
    ESTE_MES,
    client,
    datasource_id,
    factory,
    fixed_now,
    user_id,
)

URL = "/api/v1/dashboards"


@pytest.fixture
def questions(factory: sessionmaker[Session], user_id: uuid.UUID, datasource_id: str) -> list[str]:
    source = uuid.UUID(datasource_id)
    with factory() as session:
        rows = [
            SavedQuestion(user_id=user_id, datasource_id=source, name=n, plan={**ESTE_MES})
            for n in ("A", "B", "C")
        ]
        session.add_all(rows)
        session.commit()
        return [str(row.id) for row in rows]


@pytest.fixture(autouse=True)
def _session_user(client: TestClient) -> None:
    """`POST /chat` resuelve la credencial aparte: aquí, la misma sesión que el resto."""
    user = app.dependency_overrides[get_current_user]()
    app.dependency_overrides[get_principal] = lambda: Principal(
        "user", frozenset({"chat"}), user=user
    )


def _create(client: TestClient, name: str, question_ids: list[str]) -> Any:
    return client.post(URL, json={"name": name, "question_ids": question_ids})


def _panel(client: TestClient, datasource_id: str, question: str | None, **extra: Any) -> Any:
    body = {"datasource_id": datasource_id, "message": "x", "in_history": False, **extra}
    return client.post("/api/v1/chat", json=body | {"saved_question_id": question})


def test_crear_ordenar_renombrar_y_borrar(
    client: TestClient, factory: sessionmaker[Session], questions: list[str]
) -> None:
    a, b, c = questions
    created = _create(client, " Ventas ", [b, a, b])
    assert created.status_code == 201
    assert created.json()["name"] == "Ventas"
    assert created.json()["question_ids"] == [b, a]  # sin repetidas y en su orden
    _create(client, "abril", [])
    assert [d["name"] for d in client.get(URL).json()] == ["abril", "Ventas"]

    one = f"{URL}/{created.json()['id']}"
    assert client.patch(one, json={"question_ids": [c, b, a]}).json()["question_ids"] == [c, b, a]
    renamed = client.patch(one, json={"name": "Mes"}).json()
    assert renamed["name"] == "Mes" and renamed["question_ids"] == [c, b, a]

    # Al borrar una guardada sale del tablero; al borrar el tablero, las guardadas se quedan.
    assert client.delete(f"/api/v1/saved-questions/{b}").status_code == 204
    assert client.get(URL).json()[1]["question_ids"] == [c, a]
    assert client.delete(one).status_code == 204
    assert len(client.get("/api/v1/saved-questions").json()) == 2
    with factory() as session:
        assert session.scalars(select(DashboardItem)).all() == []


def test_nadie_ve_ni_cambia_los_de_otro(
    client: TestClient, factory: sessionmaker[Session], questions: list[str]
) -> None:
    mine = f"{URL}/{_create(client, 'Mío', questions).json()['id']}"
    with factory() as session:
        other = User(email="otro@b.co", password_hash="x", is_admin=True)
        session.add(other)
        session.commit()
    app.dependency_overrides[get_current_user] = lambda: other

    assert client.get(URL).json() == []
    assert client.patch(mine, json={"name": "x"}).status_code == 404
    assert client.delete(mine).status_code == 404
    # Tampoco puede poner en el suyo una pregunta ajena, y no queda un tablero a medias.
    assert _create(client, "Suyo", questions[:1]).status_code == 404
    assert client.get(URL).json() == []


def _enter_as(
    factory: sessionmaker[Session], datasource_id: str | None, role: str = "", **attributes: Any
) -> None:
    """Entra otra persona, que no administra, con ese rol en la fuente (o sin acceso a ninguna)."""
    with factory() as session:
        other = User(email="otro@b.co", password_hash="x", is_admin=False)
        session.add(other)
        session.flush()
        if datasource_id:
            source = uuid.UUID(datasource_id)
            session.add(
                Grant(user_id=other.id, datasource_id=source, role=role, attributes=attributes)
            )
        session.commit()
        session.refresh(other)
        session.expunge(other)
    app.dependency_overrides[get_current_user] = lambda: other
    app.dependency_overrides[get_principal] = lambda: Principal(
        "user", frozenset({"chat"}), user=other
    )


def _share(client: TestClient, question_ids: list[str]) -> str:
    created = _create(client, "Equipo", question_ids).json()
    assert created["shared"] is False and created["is_owner"] is True
    url = f"{URL}/{created['id']}"
    assert client.patch(url, json={"shared": True}).json()["shared"] is True
    return url


def test_uno_compartido_se_ve_sin_poder_cambiarlo(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str, questions: list[str]
) -> None:
    url = _share(client, questions[:2])
    _enter_as(factory, datasource_id, "gerencia_general")
    _create(client, "Zeta", [])

    own, shared = client.get(URL).json()  # los propios primero, aunque el nombre vaya después
    assert own["name"] == "Zeta" and own["is_owner"] is True
    assert shared["name"] == "Equipo" and shared["is_owner"] is False
    assert shared["owner"] == "a@b.co" and shared["hidden_panels"] == 0
    assert [q["name"] for q in shared["questions"]] == ["A", "B"]

    assert client.patch(url, json={"shared": False}).status_code == 404
    assert client.delete(url).status_code == 404
    # Ver la pregunta no la hace suya: ni en su lista, ni en su tablero, ni para borrarla.
    assert client.get("/api/v1/saved-questions").json() == []
    assert _create(client, "Copia", questions[:1]).status_code == 404
    assert client.delete(f"/api/v1/saved-questions/{questions[0]}").status_code == 404


def test_cada_uno_ve_los_datos_de_su_rol(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str, questions: list[str]
) -> None:
    _share(client, questions[:1])
    everything = _panel(client, datasource_id, questions[0]).json()["result"]["rows"][0][0]

    _enter_as(factory, datasource_id, "gerente_sucursal", sucursales=[1])
    mine = _panel(client, datasource_id, questions[0]).json()
    assert mine["status"] == "answered"
    assert 0 < mine["result"]["rows"][0][0] < everything
    # La que no está en un tablero compartido sigue siendo solo de su dueño.
    private = _panel(client, datasource_id, questions[1])
    assert private.status_code == 404
    assert private.json()["error"]["code"] == "saved_question_not_found"


def test_al_dejar_de_compartir_ya_no_se_ve_ni_se_ejecuta(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str, questions: list[str]
) -> None:
    url = _share(client, questions)
    owner = app.dependency_overrides[get_current_user]
    _enter_as(factory, datasource_id, "gerencia_general")
    viewer = app.dependency_overrides[get_current_user]
    assert _panel(client, datasource_id, questions[0]).status_code == 200

    app.dependency_overrides[get_current_user] = owner
    assert client.patch(url, json={"shared": False}).status_code == 200
    app.dependency_overrides[get_current_user] = viewer
    assert client.get(URL).json() == []
    assert _panel(client, datasource_id, questions[0]).status_code == 404


def test_de_una_fuente_sin_acceso_no_se_ve_nada(
    client: TestClient,
    factory: sessionmaker[Session],
    user_id: uuid.UUID,
    datasource_id: str,
    questions: list[str],
) -> None:
    with factory() as session:
        secret = Datasource(name="Nómina", dialect="sqlite", url_encrypted=b"x")
        session.add(secret)
        session.flush()
        salaries = SavedQuestion(
            user_id=user_id, datasource_id=secret.id, name="Salarios", plan={**ESTE_MES}
        )
        session.add(salaries)
        session.commit()
        salaries_id = str(salaries.id)
    _share(client, [salaries_id, questions[0]])
    _create(client, "Solo nómina", [salaries_id])
    only_secret = client.get(URL).json()[1]
    client.patch(f"{URL}/{only_secret['id']}", json={"shared": True})

    _enter_as(factory, datasource_id, "gerencia_general")
    listed = client.get(URL)
    [board] = listed.json()  # el tablero que solo tiene paneles de nómina ni siquiera aparece
    assert board["question_ids"] == [questions[0]] and board["hidden_panels"] == 1
    assert "Salarios" not in listed.text and salaries_id not in listed.text
    # Con el id tampoco: responde lo mismo que si no existiera.
    assert _panel(client, datasource_id, salaries_id).status_code == 404


def test_sin_acceso_a_ninguna_fuente_no_se_ven_los_compartidos(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str, questions: list[str]
) -> None:
    _share(client, questions)
    _enter_as(factory, None)
    assert client.get(URL).json() == []
    assert _panel(client, datasource_id, questions[0]).status_code == 403


def test_topes_y_nombre_vacio(
    client: TestClient, questions: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _create(client, "  ", []).status_code == 422
    too_many = [str(uuid.uuid4()) for _ in range(dashboards.MAX_PANELS + 1)]
    assert _create(client, "x", too_many).status_code == 422
    monkeypatch.setattr(dashboards, "MAX_DASHBOARDS", 1)
    assert _create(client, "x", questions).status_code == 201
    assert _create(client, "y", []).json()["error"]["code"] == "dashboard_limit"


def test_un_panel_no_sale_en_el_historial_ni_guarda_el_resultado_pero_si_la_auditoria(
    client: TestClient, factory: sessionmaker[Session], datasource_id: str, questions: list[str]
) -> None:
    panel = _panel(client, datasource_id, questions[0]).json()
    assert panel["status"] == "answered" and panel["result"]["rows"][0][0] > 0
    assert client.get("/api/v1/conversations").json() == []
    with factory() as session:
        assert [m.events for m in session.scalars(select(Message))] == [None, None]
        run = session.scalars(select(QueryRun)).one()
        assert run.status == "ok" and run.question == "A" and run.sql_final


def test_solo_una_guardada_en_conversacion_nueva_va_fuera_del_historial(
    client: TestClient, datasource_id: str, questions: list[str]
) -> None:
    assert _panel(client, datasource_id, None).status_code == 422
    inside = _panel(client, datasource_id, questions[0], conversation_id=str(uuid.uuid4()))
    assert inside.status_code == 422


def test_los_paneles_no_gastan_los_turnos_del_chat(
    client: TestClient,
    datasource_id: str,
    questions: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_TURNS_PER_MINUTE, "1")
    codes = [_panel(client, datasource_id, questions[0]).status_code for _ in range(7)]
    assert codes == [200] * 6 + [429]
    # El turno del chat sigue disponible: falla por no haber IA, no por el límite.
    plain = {"datasource_id": datasource_id, "message": "Hola"}
    assert client.post("/api/v1/chat", json=plain).json()["error"]["code"] == "no_provider"
