"""Un nombre que sale con el título de otra cosa."""

import importlib
from pathlib import Path

import pytest

from app.agent.sql_labels import Mislabeled, mislabeled_name
from app.semantic.schema import SemanticModel, parse_semantic_model

OMNI = Path(__file__).parents[3] / "examples" / "omnicanal"
EVALS = Path(__file__).parents[3] / "evals" / "omnicanal" / "casos"


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    return parse_semantic_model(yaml.safe_load((OMNI / "semantic-model.yaml").read_text()))


@pytest.mark.parametrize("alias", ["proveedor", "Proveedores", "nombre_proveedor"])
def test_un_producto_no_sale_como_proveedor(model: SemanticModel, alias: str) -> None:
    sql = (
        f"SELECT p.nombre AS {alias}, COUNT(*) AS n FROM garantias AS g "
        "JOIN factura_detalle AS d ON d.id = g.factura_detalle_id "
        "JOIN productos AS p ON p.id = d.producto_id GROUP BY p.nombre"
    )
    key = "productos.proveedor_id = proveedores.id"
    assert mislabeled_name(sql, model, "sqlite") == Mislabeled(
        "productos.nombre", alias, "proveedores", key
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT v.nombre AS proveedor FROM productos p JOIN proveedores v ON v.id = p.proveedor_id",
        "SELECT p.nombre AS producto, p.nombre AS articulo FROM productos p",
        "SELECT p.marca AS proveedor FROM productos p",  # puede ser lo que se quiso decir
        "SELECT j.nombre AS empleado FROM empleados e JOIN empleados j ON j.id = e.jefe_id",
        "SELECT p.nombre AS productos_del_proveedor FROM productos p",
        "WITH productos AS (SELECT nombre FROM proveedores) "
        "SELECT p.nombre AS proveedor FROM productos p",
        "esto no es sql (",
    ],
)
def test_un_titulo_correcto_o_dudoso_pasa(model: SemanticModel, sql: str) -> None:
    assert mislabeled_name(sql, model, "sqlite") is None


def test_ninguna_consulta_de_referencia_se_rechaza(model: SemanticModel) -> None:
    yaml = importlib.import_module("yaml")
    cases = [case for path in EVALS.glob("*.yaml") for case in yaml.safe_load(path.read_text())]
    queries = [case["expect"]["sql"] for case in cases if "sql" in case.get("expect", {})]
    assert len(queries) > 20
    assert [q for q in queries if mislabeled_name(q, model, "sqlite")] == []
