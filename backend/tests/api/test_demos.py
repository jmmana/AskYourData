import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.api.datasources import get_request_cipher
from app.db.models import Base, Datasource, SemanticModelVersion, User
from app.db.session import get_session, make_engine
from app.main import app
from app.security.auth import get_current_user
from app.security.crypto import make_cipher

CIPHER = make_cipher("clave-de-prueba")


@pytest.fixture
def factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[sessionmaker[Session]]:
    monkeypatch.setenv("ASKYOURDATA_DATA_DIR", str(tmp_path / "data"))
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False)
    engine.dispose()


def _client(factory: sessionmaker[Session], *, admin: bool) -> TestClient:
    def _session() -> Iterator[Session]:
        with factory() as session:
            yield session

    user = User(id=uuid.uuid4(), email="a@b.co", password_hash="x", is_admin=admin)
    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[get_request_cipher] = lambda: CIPHER
    app.dependency_overrides[get_current_user] = lambda: user
    return TestClient(app)


@pytest.fixture
def client(factory: sessionmaker[Session]) -> Iterator[TestClient]:
    yield _client(factory, admin=True)
    app.dependency_overrides.clear()


def test_lista_las_demos_disponibles_con_su_tamano(client: TestClient) -> None:
    demos = client.get("/api/v1/demos").json()

    assert [d["id"] for d in demos] == ["ventas", "omnicanal"]
    omni = demos[1]
    assert omni["tables"] == 18
    assert omni["approx_size_mb"] > 0
    assert omni["uses_internet"] is False
    assert (omni["status"], omni["datasource_id"]) == ("available", None)


def test_cargar_la_demo_omnicanal_crea_fuente_y_modelo(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    respuesta = client.post("/api/v1/demos/omnicanal")

    assert respuesta.status_code == 201
    cuerpo = respuesta.json()
    assert cuerpo["status"] == "loaded"
    actual = client.get(f"/api/v1/datasources/{cuerpo['datasource_id']}/semantic").json()
    assert actual["version"] == 1
    prueba = client.post(f"/api/v1/datasources/{cuerpo['datasource_id']}/test")
    assert prueba.json()["ok"] is True
    estados = {d["id"]: d["status"] for d in client.get("/api/v1/demos").json()}
    assert estados == {"ventas": "available", "omnicanal": "loaded"}


def test_cargar_dos_veces_es_idempotente(
    client: TestClient, factory: sessionmaker[Session]
) -> None:
    primera = client.post("/api/v1/demos/ventas")
    segunda = client.post("/api/v1/demos/ventas")

    assert (primera.status_code, segunda.status_code) == (201, 200)
    assert primera.json()["datasource_id"] == segunda.json()["datasource_id"]
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(Datasource)) == 1
        assert session.scalar(select(func.count()).select_from(SemanticModelVersion)) == 1


def test_demo_desconocida_responde_404(client: TestClient) -> None:
    respuesta = client.post("/api/v1/demos/../etc")
    assert respuesta.status_code == 404
    respuesta = client.post("/api/v1/demos/inexistente")
    assert respuesta.status_code == 404
    assert respuesta.json()["error"]["code"] == "demo_not_found"


def test_solo_administradores(factory: sessionmaker[Session]) -> None:
    cliente = _client(factory, admin=False)
    try:
        assert cliente.get("/api/v1/demos").status_code == 403
        assert cliente.post("/api/v1/demos/ventas").status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_activaciones_simultaneas_crean_una_sola_fuente(
    factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from app.demo import catalog

    directory = tmp_path / "demo"
    catalog.ensure_db(catalog.get_spec("ventas"), directory)
    barrier = threading.Barrier(4)
    original = catalog.find_datasource

    def racing(session: Session, spec: catalog.DemoSpec) -> Datasource | None:
        found = original(session, spec)
        if found is None and not session.info.get("waited"):
            session.info["waited"] = True
            barrier.wait(timeout=10)  # todos comprueban antes de que alguien inserte
        return found

    monkeypatch.setattr(catalog, "find_datasource", racing)
    results: list[bool] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            with factory() as session:
                results.append(catalog.activate(session, CIPHER, "ventas", directory)[1])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert sorted(results) == [False, False, False, True]
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(Datasource)) == 1
