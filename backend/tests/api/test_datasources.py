import uuid
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.api.datasources import get_request_cipher
from app.db.models import Base, Datasource, Grant, User
from app.db.session import get_session, make_engine
from app.demo.seed import generar
from app.engine.connections import classify_error, mask_url
from app.main import app
from app.security.auth import get_current_user
from app.security.crypto import decrypt, make_cipher

CIPHER = make_cipher("clave-de-prueba")
SECRET_URL = "postgresql+psycopg://admin:s3cr3to@db.interna:5432/ventas"


@pytest.fixture(scope="module")
def demo_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("demo") / "ventas.db"
    generar(path, seed=42, hasta=date(2025, 3, 31))
    return f"sqlite:///{path}"


@pytest.fixture
def factory(tmp_path: Path) -> Iterator[sessionmaker[Session]]:
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False)
    engine.dispose()


@pytest.fixture
def client(factory: sessionmaker[Session]) -> Iterator[TestClient]:
    def _session() -> Iterator[Session]:
        with factory() as session:
            yield session

    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[get_request_cipher] = lambda: CIPHER
    app.dependency_overrides[get_current_user] = lambda: User(email="a@b.co", is_admin=True)
    yield TestClient(app)
    app.dependency_overrides.clear()


def _create(client: TestClient, **overrides: object) -> dict[str, object]:
    body = {"name": "Ventas", "dialect": "sqlite", "url": "sqlite:///x.db", **overrides}
    response = client.post("/api/v1/datasources", json=body)
    assert response.status_code == 201, response.text
    created: dict[str, object] = response.json()
    return created


def test_crea_con_valores_por_defecto(client: TestClient) -> None:
    created = _create(client)

    assert created["execute"] is True  # conectar y usar: ejecuta con los límites de abajo
    assert created["max_rows"] == 1000
    assert created["timeout_seconds"] == 30
    assert created["privacy"] == "schema"
    assert created["analysis"] is False
    assert created["managed_by"] == "ui"


def test_el_analisis_se_activa_por_fuente(client: TestClient) -> None:
    created = _create(client, analysis=True)
    assert created["analysis"] is True
    patched = client.patch(f"/api/v1/datasources/{created['id']}", json={"analysis": False})
    assert patched.json()["analysis"] is False


def test_url_se_guarda_cifrada_y_se_devuelve_enmascarada(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    created = _create(client, dialect="postgres", url=SECRET_URL)

    assert created["url"] == "postgresql+psycopg://***:***@db.interna:5432/ventas"
    listed = client.get("/api/v1/datasources")
    assert "s3cr3to" not in listed.text
    assert "admin" not in listed.text
    with factory() as session:
        stored = session.scalars(select(Datasource)).one()
        assert b"s3cr3to" not in stored.url_encrypted
        assert decrypt(stored.url_encrypted, CIPHER) == SECRET_URL


def test_quien_no_administra_ve_solo_sus_fuentes_y_sin_el_servidor(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    mine = _create(client, dialect="postgres", url=SECRET_URL)
    _create(client, name="Nómina")
    with factory() as session:
        user = User(email="u@b.co", password_hash="x", is_admin=False)
        other = User(email="sin@b.co", password_hash="x", is_admin=False)
        session.add_all([user, other])
        session.flush()
        source = uuid.UUID(str(mine["id"]))
        session.add(Grant(user_id=user.id, datasource_id=source, role="r", attributes={}))
        session.commit()
        for row in (user, other):
            session.refresh(row)
        session.expunge_all()

    app.dependency_overrides[get_current_user] = lambda: user
    listed = client.get("/api/v1/datasources")
    assert [(d["name"], d["url"]) for d in listed.json()] == [("Ventas", "***")]
    assert "db.interna" not in listed.text and "Nómina" not in listed.text

    app.dependency_overrides[get_current_user] = lambda: other
    assert client.get("/api/v1/datasources").json() == []


def test_lista_ordenada_por_nombre(client: TestClient) -> None:
    _create(client, name="B")
    _create(client, name="A")

    assert [d["name"] for d in client.get("/api/v1/datasources").json()] == ["A", "B"]


def test_nombre_repetido_es_409(client: TestClient) -> None:
    _create(client)

    response = client.post(
        "/api/v1/datasources", json={"name": "Ventas", "dialect": "sqlite", "url": "sqlite://"}
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "name_taken"


def test_url_invalida_es_422_sin_filtrar_la_url(client: TestClient) -> None:
    response = client.post(
        "/api/v1/datasources",
        json={"name": "X", "dialect": "sqlite", "url": "no-es-una-url:secreto"},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_url"
    assert "secreto" not in response.text


def test_dialecto_y_limites_se_validan(client: TestClient) -> None:
    base = {"name": "X", "url": "sqlite://"}

    assert client.post("/api/v1/datasources", json={**base, "dialect": "db2"}).status_code == 422
    bad_rows = {**base, "dialect": "sqlite", "max_rows": 0}
    assert client.post("/api/v1/datasources", json=bad_rows).status_code == 422
    bad_privacy = {**base, "dialect": "sqlite", "privacy": "todo"}
    assert client.post("/api/v1/datasources", json=bad_privacy).status_code == 422


def test_patch_no_cambia_la_url_si_no_se_envia(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    created = _create(client, dialect="postgres", url=SECRET_URL)

    response = client.patch(
        f"/api/v1/datasources/{created['id']}", json={"max_rows": 50, "execute": True}
    )

    assert response.status_code == 200
    assert response.json()["max_rows"] == 50
    assert response.json()["execute"] is True
    with factory() as session:
        stored = session.scalars(select(Datasource)).one()
        assert decrypt(stored.url_encrypted, CIPHER) == SECRET_URL


def test_patch_reemplaza_la_url_si_se_envia(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    created = _create(client)

    response = client.patch(
        f"/api/v1/datasources/{created['id']}", json={"url": "mysql+pymysql://u:p@h/d"}
    )

    assert response.json()["url"] == "mysql+pymysql://***:***@h/d"
    with factory() as session:
        stored = session.scalars(select(Datasource)).one()
        assert decrypt(stored.url_encrypted, CIPHER) == "mysql+pymysql://u:p@h/d"


def test_patch_con_nombre_ocupado_es_409(client: TestClient) -> None:
    _create(client, name="A")
    other = _create(client, name="B")

    response = client.patch(f"/api/v1/datasources/{other['id']}", json={"name": "A"})

    assert response.status_code == 409


def test_delete_elimina(client: TestClient) -> None:
    created = _create(client)

    assert client.delete(f"/api/v1/datasources/{created['id']}").status_code == 204
    assert client.get("/api/v1/datasources").json() == []


def test_id_inexistente_es_404(client: TestClient) -> None:
    missing = uuid.uuid4()

    assert client.patch(f"/api/v1/datasources/{missing}", json={}).status_code == 404
    assert client.delete(f"/api/v1/datasources/{missing}").status_code == 404
    assert client.post(f"/api/v1/datasources/{missing}/test").status_code == 404


def test_fuente_de_config_no_se_edita_ni_se_borra(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    created = _create(client)
    with factory() as session:
        stored = session.get(Datasource, uuid.UUID(str(created["id"])))
        assert stored is not None
        stored.managed_by = "config"
        session.commit()
    path = f"/api/v1/datasources/{created['id']}"

    patched = client.patch(path, json={"max_rows": 5})
    deleted = client.delete(path)

    assert patched.status_code == 409
    assert patched.json()["error"]["code"] == "managed_by_config"
    assert deleted.status_code == 409
    assert len(client.get("/api/v1/datasources").json()) == 1


def test_prueba_de_conexion_con_la_demo_sqlite(client: TestClient, demo_url: str) -> None:
    created = _create(client, url=demo_url)

    response = client.post(f"/api/v1/datasources/{created['id']}/test")

    body = response.json()
    assert response.status_code == 200
    assert body["ok"] is True
    assert body["latency_ms"] >= 0
    assert body["server_version"][0].isdigit()
    assert body["error"] is None


def test_prueba_sin_driver_indica_el_extra(client: TestClient) -> None:
    created = _create(client, dialect="tsql", url="mssql+controlador_inexistente://u:p@h/db")

    body = client.post(f"/api/v1/datasources/{created['id']}/test").json()

    assert body["ok"] is False
    assert body["error"]["kind"] == "driver_missing"
    assert "uv sync --extra sqlserver" in body["error"]["message"]


def test_prueba_con_base_inalcanzable_es_network(client: TestClient, tmp_path: Path) -> None:
    created = _create(client, url=f"sqlite:///{tmp_path / 'no' / 'existe' / 'x.db'}")

    body = client.post(f"/api/v1/datasources/{created['id']}/test").json()

    assert body["ok"] is False
    assert body["error"]["kind"] == "network"
    assert str(tmp_path) not in body["error"]["message"]


def test_prueba_con_llave_equivocada_es_unknown(client: TestClient) -> None:
    created = _create(client)
    app.dependency_overrides[get_request_cipher] = lambda: make_cipher("otra-llave")

    body = client.post(f"/api/v1/datasources/{created['id']}/test").json()

    assert body["ok"] is False
    assert body["error"]["kind"] == "unknown"
    listed = client.get("/api/v1/datasources").json()
    assert listed[0]["url"] == "***"


def test_fuente_nueva_no_tiene_prueba_guardada(client: TestClient) -> None:
    created = _create(client)

    assert created["last_test_ok"] is None
    assert created["last_test_at"] is None
    assert created["last_test_error_kind"] is None


def test_prueba_correcta_se_guarda_y_la_lista_la_devuelve(
    client: TestClient, demo_url: str
) -> None:
    created = _create(client, url=demo_url)
    client.post(f"/api/v1/datasources/{created['id']}/test")

    listed = client.get("/api/v1/datasources").json()[0]

    assert listed["last_test_ok"] is True
    assert listed["last_test_at"] is not None
    assert listed["last_test_error_kind"] is None


def test_prueba_fallida_guarda_solo_el_tipo_de_error(client: TestClient, tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'no' / 'existe' / 'x.db'}"
    created = _create(client, url=url)
    client.post(f"/api/v1/datasources/{created['id']}/test")

    listed = client.get("/api/v1/datasources").json()[0]

    assert listed["last_test_ok"] is False
    assert listed["last_test_error_kind"] == "network"
    resultado = {k: v for k, v in listed.items() if k.startswith("last_test")}
    assert str(tmp_path) not in str(resultado)


def test_nueva_prueba_reemplaza_el_resultado_anterior(client: TestClient, demo_url: str) -> None:
    created = _create(client, dialect="tsql", url="mssql+controlador_inexistente://u:p@h/db")
    client.post(f"/api/v1/datasources/{created['id']}/test")
    assert client.get("/api/v1/datasources").json()[0]["last_test_error_kind"] == "driver_missing"

    client.patch(
        f"/api/v1/datasources/{created['id']}",
        json={"dialect": "sqlite", "url": demo_url},
    )
    client.post(f"/api/v1/datasources/{created['id']}/test")

    listed = client.get("/api/v1/datasources").json()[0]
    assert listed["last_test_ok"] is True
    assert listed["last_test_error_kind"] is None


def test_clasificacion_de_errores() -> None:
    auth = OperationalError("SELECT 1", {}, Exception('password authentication failed for "u"'))
    network = OperationalError("SELECT 1", {}, Exception("connection refused"))

    assert classify_error(auth, "postgres").kind == "auth"
    assert classify_error(network, "postgres").kind == "network"
    assert classify_error(TimeoutError(), "postgres").kind == "network"
    assert classify_error(ValueError("x"), "postgres").kind == "unknown"
    assert classify_error(ModuleNotFoundError("psycopg"), "postgres").kind == "driver_missing"


def test_mask_url_casos() -> None:
    assert mask_url("sqlite:///./demo/ventas.db") == "sqlite:///./demo/ventas.db"
    assert mask_url("postgresql://solo_usuario@h/db") == "postgresql://***@h/db"
    assert mask_url("basura") == "***"


def test_usuario_sin_admin_solo_puede_listar(client: TestClient) -> None:
    creada = _create(client)
    app.dependency_overrides[get_current_user] = lambda: User(email="u@b.co", is_admin=False)

    assert client.get("/api/v1/datasources").status_code == 200
    assert client.post("/api/v1/datasources", json={}).status_code == 403
    assert client.patch(f"/api/v1/datasources/{creada['id']}", json={}).status_code == 403
    assert client.post(f"/api/v1/datasources/{creada['id']}/test").status_code == 403
    assert client.delete(f"/api/v1/datasources/{creada['id']}").status_code == 403
    introspect_url = f"/api/v1/datasources/{creada['id']}/semantic/introspect"
    assert client.post(introspect_url, json={}).status_code == 403


def test_introspect_devuelve_vista_previa_sin_guardar(client: TestClient, demo_url: str) -> None:
    created = _create(client, url=demo_url)

    response = client.post(f"/api/v1/datasources/{created['id']}/semantic/introspect", json={})

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["tables"]) == 7
    assert {"from": "facturas.cliente_id", "to": "clientes.id"} in body["relationships"]


def test_introspect_con_patron_y_muestras(client: TestClient, demo_url: str) -> None:
    created = _create(client, url=demo_url, privacy="samples")

    response = client.post(
        f"/api/v1/datasources/{created['id']}/semantic/introspect",
        json={"table_pattern": "facturas", "sample_values": True},
    )

    assert response.status_code == 200, response.text
    columns = {c["name"]: c for c in response.json()["tables"][0]["columns"]}
    assert columns["canal"]["sample_values"] == ["MAYORISTA", "ONLINE", "TIENDA"]


def test_introspect_fuente_inexistente_es_404(client: TestClient) -> None:
    response = client.post(f"/api/v1/datasources/{uuid.uuid4()}/semantic/introspect", json={})

    assert response.status_code == 404


def test_introspect_error_de_conexion_no_filtra_la_url(client: TestClient) -> None:
    created = _create(client, url="sqlite:////no/existe/secreto/x.db")

    response = client.post(f"/api/v1/datasources/{created['id']}/semantic/introspect", json={})

    assert response.status_code == 502
    assert "secreto" not in response.text


# --------------------------------------------------------------------------- con la URL basta


def _connect(client: TestClient, url: str, **extra: object) -> dict[str, object]:
    response = client.post("/api/v1/datasources", json={"url": url, **extra})
    assert response.status_code == 201, response.text
    created: dict[str, object] = response.json()
    return created


def test_con_solo_la_url_crea_la_fuente_y_publica_el_modelo(
    client: TestClient, demo_url: str
) -> None:
    created = _connect(client, demo_url)

    assert created["name"] == "ventas"  # el archivo, sin extensión
    assert created["dialect"] == "sqlite"
    assert created["model_ready"] is True and created["model_error"] is None
    assert created["execute"] is True and created["privacy"] == "schema"  # mismos defaults
    semantic = client.get(f"/api/v1/datasources/{created['id']}/semantic").json()
    assert semantic["version"] == 1 and semantic["auto_generated"] is True
    assert len(semantic["model"]["tables"]) == 7
    assert semantic["model"]["metrics"] == []
    assert semantic["model"]["security"]["default_role"] == "lectura"
    versions = client.get(f"/api/v1/datasources/{created['id']}/semantic/versions").json()
    assert versions == [
        {
            "version": 1,
            "created_by": None,
            "created_at": versions[0]["created_at"],
            "auto_generated": True,
        }
    ]


def test_el_nombre_por_defecto_no_choca_con_otro(client: TestClient, demo_url: str) -> None:
    first = _connect(client, demo_url)
    second = _connect(client, demo_url)

    assert (first["name"], second["name"]) == ("ventas", "ventas (2)")


@pytest.mark.parametrize(
    ("url", "dialect", "name"),
    [
        ("postgres://u:clave@127.0.0.1:1/erp", "postgres", "erp"),
        ("postgresql+psycopg://u:clave@127.0.0.1:1/erp", "postgres", "erp"),
        ("mysql+pymysql://u:clave@127.0.0.1:1/tienda", "mysql", "tienda"),
        ("mariadb+pymysql://u:clave@127.0.0.1:1/tienda", "mysql", "tienda"),
        ("mssql+pyodbc://u:clave@127.0.0.1:1/nomina?driver=x", "tsql", "nomina"),
        ("oracle+oracledb://u:clave@127.0.0.1:1/?service_name=X", "oracle", "127.0.0.1"),
        ("snowflake://u:clave@cuenta/BD/ESQUEMA?warehouse=WH", "snowflake", "BD"),
        ("bigquery://proyecto/dataset", "bigquery", "dataset"),
    ],
)
def test_el_motor_de_la_url_define_el_dialecto(
    client: TestClient, url: str, dialect: str, name: str
) -> None:
    created = _connect(client, url)

    assert created["dialect"] == dialect
    assert created["name"] == name
    # Sin driver o sin base a la vista: la fuente queda creada y el error lo dice.
    assert created["model_ready"] is False
    error = str(created["model_error"])
    assert error.startswith("No se pudo leer el esquema de la base: ")
    assert "clave" not in error


def test_postgres_se_guarda_como_postgresql(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    _connect(client, "postgres://u:clave@127.0.0.1:1/erp")

    with factory() as session:
        stored = session.scalars(select(Datasource)).one()
        assert decrypt(stored.url_encrypted, CIPHER) == "postgresql://u:clave@127.0.0.1:1/erp"


def test_motor_desconocido_es_422_con_los_soportados(client: TestClient) -> None:
    response = client.post(
        "/api/v1/datasources", json={"url": "db2+ibm_db://u:s3cr3to@host/ventas"}
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unknown_url_scheme"
    assert "postgresql://" in error["message"] and "mssql://" in error["message"]
    assert "s3cr3to" not in response.text


def test_el_dialecto_explicito_manda_sobre_la_url(client: TestClient) -> None:
    created = _connect(client, "db2+ibm_db://u:p@host/ventas", dialect="postgres", name="Db2")

    assert created["dialect"] == "postgres" and created["name"] == "Db2"
    assert created["model_ready"] is False


def test_base_inalcanzable_crea_la_fuente_igual(client: TestClient, tmp_path: Path) -> None:
    created = _connect(client, f"sqlite:///{tmp_path / 'secreto' / 'x.db'}")

    assert created["model_ready"] is False
    assert "no existe" in str(created["model_error"])
    assert "secreto" not in str(created["model_error"])
    assert [d["id"] for d in client.get("/api/v1/datasources").json()] == [created["id"]]
    assert not (tmp_path / "secreto").exists()


def test_reintentar_genera_el_modelo_cuando_la_base_ya_responde(
    client: TestClient, demo_url: str, tmp_path: Path
) -> None:
    path = tmp_path / "copia.db"
    created = _connect(client, f"sqlite:///{path}")
    assert created["model_ready"] is False
    retry_url = f"/api/v1/datasources/{created['id']}/semantic/auto"

    failed = client.post(retry_url)
    assert failed.status_code == 422
    assert failed.json()["error"]["message"].startswith("No se pudo leer el esquema de la base")

    path.write_bytes(Path(demo_url.removeprefix("sqlite:///")).read_bytes())
    response = client.post(retry_url)

    assert response.status_code == 200, response.text
    assert response.json()["version"] == 1 and response.json()["auto_generated"] is True


def test_reintentar_no_toca_un_modelo_curado(client: TestClient, demo_url: str) -> None:
    created = _create(client, name="Curada", url="sqlite:///x.db")
    curated = {"version": 1, "name": "Curado", "business_context": "A mano"}
    put = client.put(
        f"/api/v1/datasources/{created['id']}/semantic",
        json={"base_version": 0, "model": curated},
    )
    assert put.status_code == 200, put.text

    response = client.post(f"/api/v1/datasources/{created['id']}/semantic/auto")

    assert response.status_code == 200
    assert response.json()["version"] == 1 and response.json()["auto_generated"] is False
    model = client.get(f"/api/v1/datasources/{created['id']}/semantic").json()["model"]
    assert model["name"] == "Curado"


def test_reintentar_es_de_administracion(client: TestClient) -> None:
    created = _create(client)
    app.dependency_overrides[get_current_user] = lambda: User(email="b@b.co", is_admin=False)

    response = client.post(f"/api/v1/datasources/{created['id']}/semantic/auto")

    assert response.status_code == 403
