from pathlib import Path

import pytest

from app.engine.connections import (
    InvalidUrlError,
    UnknownSchemeError,
    database_name,
    dialect_from_url,
    missing_sqlite_file,
    normalize_url,
)
from app.engine.dialects import Dialect


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@host:5432/ventas", "postgres"),
        ("postgresql+psycopg://u:p@host/ventas", "postgres"),
        ("postgres://u:p@host/ventas", "postgres"),
        ("mysql://u:p@host/ventas", "mysql"),
        ("mysql+pymysql://u:p@host:3306/ventas", "mysql"),
        ("mariadb+pymysql://u:p@host/ventas", "mysql"),
        ("mssql+pyodbc://u:p@host/ventas?driver=ODBC+Driver+18+for+SQL+Server", "tsql"),
        ("oracle+oracledb://u:p@host:1521/?service_name=VENTAS", "oracle"),
        ("snowflake://u:p@cuenta/BD/ESQUEMA?warehouse=WH", "snowflake"),
        ("bigquery://proyecto/dataset", "bigquery"),
        ("sqlite:///./demo/ventas.db", "sqlite"),
        ("SQLite:////tmp/copia.db", "sqlite"),
    ],
)
def test_el_dialecto_sale_del_motor_de_la_url(url: str, expected: Dialect) -> None:
    assert dialect_from_url(url) == expected


def test_motor_desconocido_lista_los_soportados_sin_filtrar_la_url() -> None:
    with pytest.raises(UnknownSchemeError) as caught:
        dialect_from_url("db2+ibm_db://usuario:s3cr3to@host/ventas")
    message = str(caught.value)
    assert "db2" in message
    assert "postgresql://" in message and "sqlite:///" in message
    assert "s3cr3to" not in message and "usuario" not in message


def test_url_sin_forma_de_url_es_invalida() -> None:
    with pytest.raises(InvalidUrlError):
        dialect_from_url("esto no es una url")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgres://u:p@h/db", "postgresql://u:p@h/db"),
        ("postgres+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("  postgresql://u:p@h/db ", "postgresql://u:p@h/db"),
        ("mysql://u:p@h/db", "mysql://u:p@h/db"),
        ("sqlite:///postgres://x.db", "sqlite:///postgres://x.db"),
    ],
)
def test_normaliza_solo_el_esquema_postgres(url: str, expected: str) -> None:
    assert normalize_url(url) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h:5432/ventas", "ventas"),
        ("mssql+pyodbc://u:p@h/erp?driver=x", "erp"),
        ("snowflake://u:p@cuenta/BD/ESQUEMA", "BD"),
        ("bigquery://proyecto/dataset", "dataset"),
        ("oracle+oracledb://u:p@servidor:1521/?service_name=X", "servidor"),
        ("sqlite:////tmp/datos/copia.db", "copia"),
        ("sqlite:///./ventas.sqlite3", "ventas"),
        ("sqlite://", None),
        ("sqlite:///:memory:", None),
    ],
)
def test_nombre_de_la_base_desde_la_url(url: str, expected: str | None) -> None:
    assert database_name(url) == expected


def test_detecta_el_archivo_sqlite_que_no_existe(tmp_path: Path) -> None:
    existing = tmp_path / "si.db"
    existing.write_bytes(b"")
    assert missing_sqlite_file(f"sqlite:///{tmp_path / 'no.db'}") is True
    assert missing_sqlite_file(f"sqlite:///{existing}") is False
    assert missing_sqlite_file("sqlite://") is False
    assert missing_sqlite_file("postgresql://u:p@h/db") is False
    assert not (tmp_path / "no.db").exists()
