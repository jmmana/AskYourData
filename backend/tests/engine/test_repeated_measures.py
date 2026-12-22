"""Sumar un valor que la unión repite infla la cifra: se detecta en el SQL de la IA."""

from pathlib import Path

import pytest
import yaml

from app.engine.joins import RepeatedMeasure, repeated_measure
from app.semantic.schema import SemanticModel, parse_semantic_model

ROOT = Path(__file__).parents[3]


def _model(name: str) -> SemanticModel:
    path = ROOT / f"examples/{name}/semantic-model.yaml"
    return parse_semantic_model(yaml.safe_load(path.read_text(encoding="utf-8")))


OMNICANAL = _model("omnicanal")
LINES = "FROM facturas f JOIN factura_detalle d ON d.factura_id = f.id"
GOALS = (
    "FROM metas_ventas t JOIN sucursales s ON s.id = t.sucursal_id "
    "JOIN facturas f ON f.sucursal_id = s.id"
)


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (f"SELECT SUM(f.total) {LINES}", ("facturas", "total", "factura_detalle")),
        (f"SELECT SUM(total) {LINES}", ("facturas", "total", "factura_detalle")),
        (f"SELECT COUNT(f.id) {LINES}", ("facturas", "id", "factura_detalle")),
        (
            "SELECT SUM(f.total) FROM facturas f, factura_detalle d WHERE d.factura_id = f.id",
            ("facturas", "total", "factura_detalle"),
        ),
        (
            f"SELECT SUM(CASE WHEN d.cantidad > 1 THEN f.total ELSE 0 END) {LINES}",
            ("facturas", "total", "factura_detalle"),
        ),
        (
            f"SELECT * FROM (SELECT SUM(f.total) AS t {LINES}) x",
            ("facturas", "total", "factura_detalle"),
        ),
        # Sin fijar el mes hay una meta por mes: cada factura se repite.
        (
            f"SELECT SUM(f.total) {GOALS} WHERE strftime('%m', t.mes) = '10'",
            ("facturas", "total", "metas_ventas"),
        ),
        # Pagos y líneas de una misma factura se multiplican entre sí.
        (
            f"SELECT SUM(p.valor) {LINES} JOIN pagos p ON p.factura_id = f.id",
            ("pagos", "valor", "factura_detalle"),
        ),
    ],
)
def test_detecta_el_valor_repetido(sql: str, expected: tuple[str, str, str]) -> None:
    assert repeated_measure(sql, OMNICANAL, "sqlite") == RepeatedMeasure(*expected)


@pytest.mark.parametrize(
    "sql",
    [
        f"SELECT SUM(d.total_linea) {LINES}",
        f"SELECT COUNT(DISTINCT f.id), COUNT(*), MAX(f.total), AVG(f.total) {LINES}",
        f"SELECT SUM(d.cantidad * p.costo) {LINES} JOIN productos p ON p.id = d.producto_id",
        "SELECT s.nombre, SUM(f.total) FROM facturas f JOIN sucursales s ON s.id = f.sucursal_id "
        "GROUP BY s.nombre",
        "SELECT SUM(f.total) FROM facturas f WHERE EXISTS "
        "(SELECT 1 FROM factura_detalle d WHERE d.factura_id = f.id)",
        "SELECT SUM(f.total) FROM facturas f JOIN (SELECT factura_id, SUM(cantidad) AS n "
        "FROM factura_detalle GROUP BY factura_id) d ON d.factura_id = f.id",
        "WITH factura_detalle AS (SELECT 1 AS factura_id) " + f"SELECT SUM(f.total) {LINES}",
        "SELECT COUNT(p.id) FROM productos p LEFT JOIN factura_detalle d ON d.producto_id = p.id "
        "WHERE d.id IS NULL",
        f"SELECT SUM(f.total) {GOALS} WHERE t.mes = '2026-10-01'",
        "esto no es SQL (",
    ],
)
def test_no_molesta_a_las_consultas_correctas(sql: str) -> None:
    assert repeated_measure(sql, OMNICANAL, "sqlite") is None


@pytest.mark.parametrize("name", ["ventas", "omnicanal"])
def test_no_marca_ningun_sql_de_referencia(name: str) -> None:
    model = _model(name)
    marked, seen = {}, 0
    for path in sorted((ROOT / f"evals/{name}/casos").glob("*.yaml")):
        for case in yaml.safe_load(path.read_text(encoding="utf-8")):
            if sql := (case.get("expect") or {}).get("sql"):
                seen += 1
                if found := repeated_measure(sql, model, "sqlite"):
                    marked[case["id"]] = found
    assert seen > 0
    assert marked == {}
