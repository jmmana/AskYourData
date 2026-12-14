"""Conectar la base y usarla: con la URL de la base del cliente ya se puede preguntar.

La base es la demo «Ventas» generada en un temporal, conectada como si fuera la base propia de
un cliente: sin el modelo curado de la demo. El modelo sale solo del esquema (sin métricas) y el
agente responde con SQL libre validado por el guardián. La IA es el proveedor simulado.
"""

import json
import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api import chat
from app.api.datasources import get_request_cipher
from app.db.models import Base, Datasource, Provider, SemanticModelVersion, User
from app.db.session import get_session, make_engine
from app.demo import catalog
from app.engine.guard import guards
from app.integrations.api_keys import Principal, get_principal
from app.integrations.embed_sessions import Caller, get_caller
from app.main import app
from app.security.auth import get_current_user
from app.security.crypto import encrypt, make_cipher

from .test_chat_stream import Sse

CIPHER = make_cipher("clave-de-prueba")
PAGADAS = "SELECT COUNT(*) AS facturas FROM facturas WHERE estado = 'PAGADA'"
PLAN_SQL = {"intent": "sql", "reasoning": "Cuento las facturas pagadas.", "sql": PAGADAS}


@pytest.fixture(scope="module")
def customer_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """La base «del cliente»: la demo generada con su semilla, sin su modelo semántico."""
    return catalog.ensure_db(catalog.DEMOS["ventas"], tmp_path_factory.mktemp("cliente"))


@pytest.fixture
def factory(tmp_path: Path) -> Iterator[sessionmaker[Session]]:
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False)
    engine.dispose()


def _as(user: User) -> None:
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_caller] = lambda: Caller(user=user)
    app.dependency_overrides[chat.get_stream_caller] = lambda: Caller(user=user)
    app.dependency_overrides[get_principal] = lambda: Principal(
        "user", frozenset({"chat"}), user=user
    )


@pytest.fixture
def client(factory: sessionmaker[Session]) -> Iterator[TestClient]:
    def _session() -> Iterator[Session]:
        with factory() as session:
            yield session

    with factory() as session:
        admin = User(email="admin@empresa.co", password_hash="x", is_admin=True)
        session.add(admin)
        session.commit()
    guards.clear()
    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[get_request_cipher] = lambda: CIPHER
    _as(admin)
    yield TestClient(app)
    app.dependency_overrides.clear()


def _provider(factory: sessionmaker[Session], *responses: Any) -> None:
    texts = [r if isinstance(r, str) else json.dumps(r) for r in responses]
    with factory() as session:
        session.add(
            Provider(
                name="simulado",
                kind="fake",
                model="fake-1",
                config={"responses": texts},
                is_default=True,
            )
        )
        session.commit()


def _ask(client: TestClient, datasource_id: str, message: str) -> Any:
    return client.post("/api/v1/chat", json={"datasource_id": datasource_id, "message": message})


def _paid_invoices(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        count: int = conn.execute(PAGADAS).fetchone()[0]
    return count


def test_con_solo_la_url_ya_se_puede_preguntar(
    client: TestClient, factory: sessionmaker[Session], customer_db: Path
) -> None:
    expected = _paid_invoices(customer_db)
    created = client.post("/api/v1/datasources", json={"url": f"sqlite:///{customer_db}"})
    assert created.status_code == 201, created.text
    source = created.json()
    assert source["model_ready"] is True
    # Por defecto ejecuta: solo lectura, con `max_rows` y `timeout_seconds`.
    assert source["execute"] is True
    _provider(factory, PLAN_SQL)

    turn = _ask(client, source["id"], "¿Cuántas facturas pagadas hay?")

    assert turn.status_code == 200, turn.text
    body = turn.json()
    assert body["status"] == "answered", body
    assert body["reasoning"] == "Cuento las facturas pagadas."
    assert body["sql"]["origin"] == "llm"
    assert body["sql"]["sql"].upper().startswith("SELECT COUNT(*)")
    assert "LIMIT" in body["sql"]["sql"].upper()  # el guardián puso el límite de filas
    assert body["result"]["rows"] == [[expected]]
    # Privacidad «solo esquema» (por defecto): la IA no ve la cifra; la respuesta no usa IA.
    assert body["answer"] == f"Resultado: {expected:,}.".replace(",", ".")


def test_con_execute_false_solo_entrega_el_sql(
    client: TestClient, factory: sessionmaker[Session], customer_db: Path
) -> None:
    url = f"sqlite:///{customer_db}"
    created = client.post("/api/v1/datasources", json={"url": url, "execute": False}).json()
    assert created["model_ready"] is True
    _provider(factory, PLAN_SQL)

    body = _ask(client, created["id"], "¿Cuántas facturas pagadas hay?").json()

    assert body["status"] == "answered", body
    assert body["sql"]["sql"].upper().startswith("SELECT COUNT(*)")
    assert "result" not in body
    assert body["answer"] == (
        "Armé y validé la consulta, pero esta fuente no ejecuta consultas. Revisa el SQL."
    )


def test_una_relacion_leida_de_las_llaves_permite_unir_tablas(
    client: TestClient, factory: sessionmaker[Session], customer_db: Path
) -> None:
    created = client.post(
        "/api/v1/datasources", json={"url": f"sqlite:///{customer_db}", "execute": True}
    ).json()
    join = (
        "SELECT s.ciudad, COUNT(*) AS facturas FROM facturas f "
        "JOIN sucursales s ON s.id = f.sucursal_id GROUP BY s.ciudad ORDER BY facturas DESC"
    )
    _provider(factory, {"intent": "sql", "reasoning": "Facturas por ciudad.", "sql": join})

    body = _ask(client, created["id"], "¿Cuántas facturas hay por ciudad?").json()

    assert body["status"] == "answered", body
    assert body["result"]["columns"] == ["ciudad", "facturas"]
    assert len(body["result"]["rows"]) > 1


def test_el_guardian_sigue_rechazando_escrituras(
    client: TestClient, factory: sessionmaker[Session], customer_db: Path
) -> None:
    created = client.post(
        "/api/v1/datasources", json={"url": f"sqlite:///{customer_db}", "execute": True}
    ).json()
    borrar = {"intent": "sql", "reasoning": "Borro.", "sql": "DELETE FROM facturas"}
    _provider(factory, borrar, borrar)

    body = _ask(client, created["id"], "borra las facturas").json()

    assert body["status"] == "rejected", body
    assert body["error"]["code"] == "sql_rejected"
    assert _paid_invoices(customer_db) > 0


def test_una_fuente_vieja_sin_modelo_lo_genera_al_preguntar(
    client: TestClient, factory: sessionmaker[Session], customer_db: Path
) -> None:
    with factory() as session:
        old = Datasource(
            name="Creada antes del cambio",
            dialect="sqlite",
            url_encrypted=encrypt(f"sqlite:///{customer_db}", CIPHER),
            execute=True,
        )
        session.add(old)
        session.commit()
        old_id = str(old.id)
    _provider(factory, PLAN_SQL)

    response = client.post(
        "/api/v1/chat/stream",
        json={"datasource_id": old_id, "message": "¿Cuántas facturas pagadas hay?"},
    )

    assert response.status_code == 200, response.text
    sse = Sse(response.text)
    assert "error" not in sse.types, sse.events
    assert sse.first("result")["rows"] == [[_paid_invoices(customer_db)]]
    with factory() as session:
        (version,) = session.query(SemanticModelVersion).all()
        assert version.version == 1 and version.auto_generated is True


def test_si_no_se_puede_leer_el_esquema_el_chat_dice_por_que(
    client: TestClient, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    secret = tmp_path / "secreto-del-cliente" / "ventas.db"
    created = client.post("/api/v1/datasources", json={"url": f"sqlite:///{secret}"}).json()
    assert created["model_ready"] is False
    _provider(factory, PLAN_SQL)

    response = _ask(client, created["id"], "¿Cuántas facturas pagadas hay?")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "schema_unreadable"
    assert error["message"] == (
        "No se pudo leer el esquema de la base: el archivo de la base SQLite no existe"
    )
    assert "secreto-del-cliente" not in response.text


def test_quien_no_es_administrador_no_dispara_la_generacion(
    client: TestClient, factory: sessionmaker[Session], customer_db: Path
) -> None:
    with factory() as session:
        source = Datasource(
            name="Sin modelo",
            dialect="sqlite",
            url_encrypted=encrypt(f"sqlite:///{customer_db}", CIPHER),
        )
        session.add(source)
        session.commit()
        source_id = str(source.id)
    _provider(factory, PLAN_SQL)
    _as(User(id=uuid.uuid4(), email="analista@empresa.co", is_admin=False))

    response = _ask(client, source_id, "¿Cuántas facturas pagadas hay?")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "semantic_model_not_found"
    with factory() as session:
        assert session.query(SemanticModelVersion).count() == 0
