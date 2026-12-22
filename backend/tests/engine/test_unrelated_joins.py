"""Una unión sin condición real multiplica filas y da cifras falsas: se rechaza."""

import uuid
from pathlib import Path

import pytest
import yaml

from app.db.models import Datasource
from app.engine.guard import UNRELATED_JOIN, GuardCache, GuardResult, check_sql
from app.semantic.schema import parse_semantic_model

ROOT = Path(__file__).parents[3]
OMNICANAL = parse_semantic_model(
    yaml.safe_load((ROOT / "examples/omnicanal/semantic-model.yaml").read_text(encoding="utf-8"))
)


def _check(sql: str) -> GuardResult:
    source = Datasource(id=uuid.uuid4(), name="demo", dialect="sqlite", max_rows=500)
    return check_sql(sql, OMNICANAL, source, 1, None, GuardCache())


@pytest.mark.parametrize(
    "sql",
    [
        # El caso real: «recaudo por medio de pago» inventado a partir del inventario.
        "SELECT mp.nombre, SUM(mi.cantidad * p.precio_lista) AS recaudo FROM medios_pago mp "
        "JOIN movimientos_inventario mi ON 1 = 1 JOIN productos p ON mi.producto_id = p.id "
        "GROUP BY mp.nombre",
        "SELECT COUNT(*) FROM facturas f JOIN sucursales s ON TRUE",
        "SELECT COUNT(*) FROM facturas f CROSS JOIN sucursales s",
        "SELECT COUNT(*) FROM facturas, sucursales",
        "SELECT COUNT(*) FROM facturas f JOIN sucursales s ON s.id = 1",
        "SELECT COUNT(*) FROM facturas f JOIN sucursales s ON f.id = f.id",
        "SELECT * FROM (SELECT f.id FROM facturas f JOIN sucursales s ON 1 = 1) t",
        "SELECT COUNT(*) FROM facturas f JOIN (SELECT id FROM sucursales) s ON 1 = 1",
        "SELECT COUNT(*) FROM facturas f JOIN (SELECT 1 AS x FROM sucursales) s ON 1 = 1",
    ],
)
def test_rechaza_uniones_sin_condicion(sql: str) -> None:
    result = _check(sql)

    assert not result.allowed
    assert result.sql is None
    assert [v.code for v in result.violations] == [UNRELATED_JOIN]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM facturas f JOIN sucursales s ON s.id = f.sucursal_id",
        "SELECT COUNT(*) FROM facturas f, sucursales s WHERE s.id = f.sucursal_id",
        "SELECT COUNT(*) FROM facturas JOIN sucursales ON sucursal_id = sucursales.id",
        # Condición por rango de fechas.
        "SELECT COUNT(*) FROM facturas f JOIN promociones p ON f.fecha >= p.fecha_inicio",
        # Un total de una sola fila no multiplica nada.
        "SELECT f.id, f.total / t.v FROM facturas f "
        "CROSS JOIN (SELECT SUM(total) v, 100 AS base FROM facturas) t",
        "WITH t AS (SELECT SUM(total) v FROM facturas) SELECT f.id FROM facturas f JOIN t ON 1 = 1",
        # Las dos tablas cruzadas se relacionan a través de una tercera.
        "SELECT s.nombre, m.tipo FROM sucursales s CROSS JOIN medios_pago m "
        "LEFT JOIN pagos g ON g.medio_pago_id = m.id AND g.sucursal_id = s.id",
        "WITH RECURSIVE e(i) AS (SELECT id FROM empleados UNION ALL "
        "SELECT x.id FROM empleados x JOIN e ON x.jefe_id = e.i) SELECT COUNT(*) FROM e",
    ],
)
def test_acepta_uniones_relacionadas(sql: str) -> None:
    assert _check(sql).allowed, _check(sql).violations


@pytest.mark.parametrize("conjunto", ["ventas", "omnicanal"])
def test_no_rechaza_ningun_sql_de_los_sets_dorados(conjunto: str) -> None:
    from app.engine.joins import unrelated_sources

    model = parse_semantic_model(
        yaml.safe_load((ROOT / f"examples/{conjunto}/semantic-model.yaml").read_text())
    )
    revisados = 0
    for archivo in (ROOT / "evals" / conjunto / "casos").glob("*.yaml"):
        for caso in yaml.safe_load(archivo.read_text(encoding="utf-8")):
            if sql := (caso.get("expect") or {}).get("sql"):
                assert unrelated_sources(sql, model, "sqlite") == (), caso["id"]
                revisados += 1
    assert revisados > 50
