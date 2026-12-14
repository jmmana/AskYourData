"""Modelo automático al conectar una base (app/semantic/auto.py)."""

import sqlite3
import uuid
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base, Datasource
from app.db.session import make_engine
from app.demo.seed import generar
from app.engine.guard import GuardCache, check_sql
from app.security.crypto import encrypt, make_cipher
from app.semantic import auto, store
from app.semantic.auto import AUTO_ROLE, AutoModelError, build_model, ensure_published_model
from app.semantic.schema import SemanticModel

CIPHER = make_cipher("clave-de-prueba")
SECRET = "s3cr3to-de-prueba"


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("cliente") / "ventas.db"
    generar(path, seed=42, hasta=date(2025, 3, 31))
    return path


@pytest.fixture
def session(tmp_path: Path) -> Iterator[Session]:
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as db:
        yield db
    engine.dispose()


def _datasource(session: Session, url: str, name: str = "Ventas") -> Datasource:
    datasource = Datasource(name=name, dialect="sqlite", url_encrypted=encrypt(url, CIPHER))
    session.add(datasource)
    session.commit()
    return datasource


def test_el_modelo_trae_tablas_columnas_llaves_relaciones_y_un_rol_que_lee_todo(
    session: Session, demo_db: Path
) -> None:
    datasource = _datasource(session, f"sqlite:///{demo_db}")

    model = build_model(datasource, f"sqlite:///{demo_db}")

    tables = {t.name: t for t in model.tables}
    assert set(tables) == {
        "sucursales",
        "productos",
        "clientes",
        "facturas",
        "factura_detalle",
        "ventas_diarias",
        "ventas_mensuales",
    }
    assert tables["facturas"].primary_key == ["id"]
    assert all(c.type for c in tables["facturas"].columns)
    relations = {(r.from_, r.to) for r in model.relationships}
    assert ("facturas.sucursal_id", "sucursales.id") in relations
    assert ("factura_detalle.factura_id", "facturas.id") in relations
    assert model.name == "Ventas"
    assert model.dialect == "sqlite"
    assert model.metrics == [] and model.summary_tables == []
    assert model.security.default_role == AUTO_ROLE
    (role,) = model.security.roles
    assert role.name == AUTO_ROLE and role.filters == [] and role.hidden_tables == []
    # El guardián del rol por defecto deja leer cualquier tabla del esquema.
    cache = GuardCache()
    for name in tables:
        verdict = check_sql(f"SELECT COUNT(*) FROM {name}", model, datasource, 1, cache=cache)
        assert verdict.allowed, verdict.violations


def test_publica_la_version_1_marcada_como_automatica_y_no_repite(
    session: Session, demo_db: Path
) -> None:
    datasource = _datasource(session, f"sqlite:///{demo_db}")

    first = ensure_published_model(session, datasource, CIPHER)
    again = ensure_published_model(session, datasource, CIPHER)

    assert first.version == 1 and first.auto_generated is True and first.created_by is None
    assert again.id == first.id
    assert [row.version for row in store.list_versions(session, datasource.id)] == [1]
    SemanticModel.model_validate(first.model)


def test_un_modelo_que_ya_existe_nunca_se_reemplaza(session: Session, demo_db: Path) -> None:
    datasource = _datasource(session, f"sqlite:///{demo_db}")
    curated = SemanticModel(version=1, name="Curado a mano", business_context="Hecho a mano")
    store.publish(session, datasource.id, curated, base_version=0)

    row = ensure_published_model(session, datasource, CIPHER)

    assert row.version == 1 and row.auto_generated is False
    assert row.model["name"] == "Curado a mano"
    assert len(store.list_versions(session, datasource.id)) == 1


def test_si_otra_peticion_publica_primero_manda_la_suya(
    session: Session, demo_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasource = _datasource(session, f"sqlite:///{demo_db}")
    real_build = auto.build_model

    def build_while_someone_publishes(ds: Datasource, url: str) -> SemanticModel:
        model = real_build(ds, url)
        store.publish(session, ds.id, SemanticModel(version=1, name="La otra"), base_version=0)
        return model

    monkeypatch.setattr(auto, "build_model", build_while_someone_publishes)

    row = ensure_published_model(session, datasource, CIPHER)

    assert row.model["name"] == "La otra"
    assert len(store.list_versions(session, datasource.id)) == 1


def test_base_inalcanzable_da_un_error_claro_sin_credenciales(session: Session) -> None:
    url = f"postgresql://admin:{SECRET}@127.0.0.1:1/ventas"
    datasource = Datasource(name="Pg", dialect="postgres", url_encrypted=encrypt(url, CIPHER))
    session.add(datasource)
    session.commit()

    with pytest.raises(AutoModelError) as caught:
        ensure_published_model(session, datasource, CIPHER)

    assert caught.value.message.startswith("No se pudo leer el esquema de la base: ")
    assert SECRET not in caught.value.message and "admin" not in caught.value.message
    assert store.current(session, datasource.id) is None


def test_archivo_sqlite_inexistente_no_se_crea_vacio(session: Session, tmp_path: Path) -> None:
    missing = tmp_path / "no" / "existe.db"
    datasource = _datasource(session, f"sqlite:///{missing}")

    with pytest.raises(AutoModelError) as caught:
        ensure_published_model(session, datasource, CIPHER)

    assert caught.value.status_code == 422
    assert "no existe" in caught.value.message
    assert not missing.exists()


def test_base_sin_tablas_no_publica_un_modelo_vacio(session: Session, tmp_path: Path) -> None:
    empty = tmp_path / "vacia.db"
    sqlite3.connect(empty).close()
    datasource = _datasource(session, f"sqlite:///{empty}")

    with pytest.raises(AutoModelError) as caught:
        ensure_published_model(session, datasource, CIPHER)

    assert "no hay tablas" in caught.value.message
    assert store.current(session, datasource.id) is None


def test_llave_cambiada_se_informa(session: Session, demo_db: Path) -> None:
    datasource = _datasource(session, f"sqlite:///{demo_db}")

    with pytest.raises(AutoModelError) as caught:
        ensure_published_model(session, datasource, make_cipher("otra-llave-de-prueba"))

    assert caught.value.code == "secret_key_changed"
    assert store.current(session, datasource.id) is None


def test_el_nombre_del_modelo_es_el_de_la_fuente(session: Session, demo_db: Path) -> None:
    datasource = _datasource(session, f"sqlite:///{demo_db}", name=f"Cliente {uuid.uuid4().hex}")
    model = build_model(datasource, f"sqlite:///{demo_db}")
    assert model.name == datasource.name
