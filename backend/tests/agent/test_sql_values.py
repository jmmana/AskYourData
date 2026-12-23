"""Ajustes al SQL de la IA: textos reales, la fecha de hoy y divisiones con decimales."""

import importlib
from datetime import date
from pathlib import Path

import pytest

from app.agent.sql_values import MAX_LOOKUPS, adjust_sql
from app.semantic.schema import SemanticModel, parse_semantic_model

OMNI = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
TODAY = date(2026, 11, 25)
VALUES = {
    "empleados.cargo": ["Director comercial", "Gerente regional"],
    "clientes.segmento": ["EMPRESA", "PERSONA"],
    "garantias.estado": ["APROBADA", "EN_REVISION", "RECHAZADA"],
    "empleados.nombre": ["María"],
    "productos.marca": ["Dorada", *(f"Marca {n}" for n in range(19))],
}


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    return parse_semantic_model(yaml.safe_load(OMNI.read_text()))


def _run(sql: str) -> list[str]:
    return next((values for field, values in VALUES.items() if f"DISTINCT {field} " in sql), [])


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT id FROM empleados WHERE cargo = 'director comercial'", "'Director comercial'"),
        ("SELECT e.id FROM empleados AS e WHERE 'director comercial' = e.cargo", "'Director com"),
        ("SELECT id FROM garantias WHERE estado = 'APROBADO'", "estado = 'APROBADA'"),
        ("SELECT id FROM garantias WHERE estado IN ('rechazados')", "('RECHAZADA')"),
        ("SELECT id FROM clientes WHERE segmento IN ('empresas', 'PERSONA')", "('EMPRESA', 'PER"),
        (
            "WITH RECURSIVE j AS (SELECT id FROM empleados WHERE cargo = 'director comercial' "
            "UNION ALL SELECT e.id FROM empleados AS e JOIN j ON e.jefe_id = j.id) "
            "SELECT COUNT(*) FROM j",
            "cargo = 'Director comercial'",
        ),
    ],
)
def test_un_texto_se_cambia_por_su_valor_real(
    model: SemanticModel, sql: str, expected: str
) -> None:
    assert expected in adjust_sql(sql, model, "sqlite", TODAY, _run)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM empleados WHERE cargo = 'Director comercial'",  # ya es el real
        "SELECT id FROM empleados WHERE cargo = 'astronauta'",  # no existe: no se adivina
        "SELECT id FROM empleados WHERE nombre = 'Mario'",  # otra persona, no otro género
        "SELECT id FROM productos WHERE marca = 'Dorado'",  # tantos valores no son categorías
        "SELECT id FROM empleados WHERE cargo LIKE '%director%'",
        "WITH empleados AS (SELECT 1 AS cargo) SELECT 1 FROM empleados WHERE cargo = 'x'",
        "esto no es sql (",
    ],
)
def test_lo_que_no_se_puede_mejorar_queda_igual(model: SemanticModel, sql: str) -> None:
    assert adjust_sql(sql, model, "sqlite", TODAY, _run) == sql


def test_sin_ejecucion_no_busca_valores_y_con_ella_hay_un_tope(model: SemanticModel) -> None:
    sql = "SELECT id FROM empleados WHERE cargo = 'director comercial'"
    assert adjust_sql(sql, model, "sqlite", TODAY, None) == sql
    calls: list[str] = []
    many = ", ".join(f"'valor{chr(97 + i)}'" for i in range(MAX_LOOKUPS + 3))
    sql = f"SELECT id FROM empleados WHERE cargo IN ({many})"

    def count(query: str) -> list[str]:
        calls.append(query)
        return []

    assert adjust_sql(sql, model, "sqlite", TODAY, count) == sql
    assert len({q for q in calls if "valor" in q}) <= MAX_LOOKUPS * 2


@pytest.mark.parametrize(
    ("dialect", "sql", "expected"),
    [
        (
            "sqlite",
            "SELECT 1 FROM facturas WHERE fecha >= DATE('now', 'start of month')",
            "'2026-11-25'",
        ),
        ("sqlite", "SELECT STRFTIME('%Y', 'now')", "'2026-11-25'"),
        ("postgres", "SELECT 1 FROM facturas WHERE fecha = CURRENT_DATE", "'2026-11-25'"),
    ],
)
def test_hoy_es_el_dia_del_modelo(
    model: SemanticModel, dialect: str, sql: str, expected: str
) -> None:
    adjusted = adjust_sql(sql, model, dialect, TODAY, None)
    assert expected in adjusted and "now" not in adjusted.lower()


def test_un_texto_now_que_no_es_la_hora_y_la_hora_local_no_se_tocan(model: SemanticModel) -> None:
    for sql in (
        "SELECT id FROM clientes WHERE nombre = 'now'",
        "SELECT DATE('now', 'localtime')",
        "SELECT DATETIME('now', '-2 hours')",
    ):
        assert adjust_sql(sql, model, "sqlite", TODAY, None) == sql


@pytest.mark.parametrize("dialect", ["sqlite", "postgres", "tsql"])
def test_dividir_totales_conserva_los_decimales(model: SemanticModel, dialect: str) -> None:
    sql = "SELECT SUM(f.total) / COUNT(f.id) AS ticket FROM facturas AS f"
    assert "1.0" in adjust_sql(sql, model, dialect, TODAY, None)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT (mes - 1) / 3 FROM metas_ventas",  # busca el entero
        "SELECT SUM(total) * 100.0 / COUNT(id) FROM facturas",
        "SELECT CAST(SUM(total) AS REAL) / COUNT(id) FROM facturas",
    ],
)
def test_otras_divisiones_no_se_tocan(model: SemanticModel, sql: str) -> None:
    assert adjust_sql(sql, model, "sqlite", TODAY, None) == sql


@pytest.mark.parametrize(
    ("sql", "added"),
    [
        ("SELECT nombre FROM productos ORDER BY precio_lista DESC LIMIT 1", "precio_lista"),
        (
            "SELECT s.nombre FROM sucursales AS s ORDER BY s.abierta_desde LIMIT 1",
            "s.abierta_desde",
        ),
        (
            "SELECT fecha FROM facturas GROUP BY fecha ORDER BY SUM(total) DESC LIMIT 1",
            "SUM(total) AS valor",
        ),
    ],
)
def test_un_superlativo_muestra_su_valor(model: SemanticModel, sql: str, added: str) -> None:
    adjusted = adjust_sql(sql, model, "sqlite", TODAY, None)
    assert adjusted.partition(" FROM ")[0].endswith(f", {added}")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT nombre, precio_lista FROM productos ORDER BY precio_lista DESC LIMIT 1",
        "SELECT nombre, precio_lista AS p FROM productos ORDER BY precio_lista DESC LIMIT 1",
        "SELECT nombre, precio_lista AS p FROM productos ORDER BY p DESC LIMIT 1",
        "SELECT * FROM productos ORDER BY precio_lista DESC LIMIT 1",
        "SELECT nombre FROM productos ORDER BY precio_lista DESC",
        "SELECT nombre FROM productos ORDER BY nombre LIMIT 5",
        "SELECT nombre FROM productos ORDER BY id LIMIT 5",
        "SELECT DISTINCT marca FROM productos ORDER BY precio_lista LIMIT 5",
    ],
)
def test_no_agrega_una_columna_que_sobra(model: SemanticModel, sql: str) -> None:
    assert adjust_sql(sql, model, "sqlite", TODAY, None) == sql
