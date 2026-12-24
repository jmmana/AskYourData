"""Rol deducido de las columnas que el modelo automático no clasifica."""

import pytest

from app.semantic.roles import with_roles
from app.semantic.schema import parse_semantic_model


@pytest.mark.parametrize(
    ("kind", "role"),
    [
        ("VARCHAR(20)", "dimension"),
        ('NVARCHAR(40) COLLATE "Latin1_General_CI_AS"', "dimension"),
        ("LONGTEXT", "dimension"),
        ("ENUM('A','B')", "dimension"),
        ("DATETIME2", "time"),
        ("TIMESTAMP", "time"),
        ("NUMERIC(10, 2)", "measure"),
        ("BIGINT", "measure"),
        ("INTEGER", "measure"),
        ("INT4", "measure"),
        ("MONEY", "measure"),
        ("UNIQUEIDENTIFIER", "id"),
        ("INTERVAL", "other"),
        ("BOOLEAN", "other"),
        (None, "other"),
    ],
)
def test_el_tipo_da_el_rol(kind: str | None, role: str) -> None:
    model = parse_semantic_model(
        {
            "version": 1,
            "name": "x",
            "tables": [{"name": "t", "columns": [{"name": "c", "type": kind}]}],
        }
    )
    assert with_roles(model).tables[0].columns[0].role == role
    assert model.tables[0].columns[0].role == "other"  # el modelo recibido no cambia


def test_las_llaves_son_id_y_lo_clasificado_a_mano_manda() -> None:
    model = parse_semantic_model(
        {
            "version": 1,
            "name": "x",
            "tables": [
                {
                    "name": "a",
                    "primary_key": ["code"],
                    "columns": [
                        {"name": "code", "type": "TEXT"},
                        {"name": "b_id", "type": "INTEGER"},
                        {"name": "year", "type": "INTEGER", "role": "dimension"},
                    ],
                },
                {"name": "b", "columns": [{"name": "id", "type": "INTEGER"}]},
            ],
            "relationships": [{"from": "a.b_id", "to": "b.id"}],
        }
    )
    roles = {c.name: c.role for t in with_roles(model).tables for c in t.columns}
    assert roles == {"code": "id", "b_id": "id", "year": "dimension", "id": "id"}
