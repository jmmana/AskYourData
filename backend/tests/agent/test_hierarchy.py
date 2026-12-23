"""Los niveles entre una métrica y un cargo se cuentan en la base, no los adivina la IA."""

from pathlib import Path

import pytest
import yaml

from app.agent.hierarchy import MAX_LEVELS, join_path, unclimbed_levels
from app.engine.catalog import PlanFilter
from app.semantic.schema import SemanticModel, parse_semantic_model

OMNI = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
ITEM = PlanFilter("empleados.cargo", "=", "Gerente regional")
PARENT = "empleados.jefe_id"


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    return parse_semantic_model(yaml.safe_load(OMNI.read_text(encoding="utf-8")))


@pytest.mark.parametrize("dialect", ["sqlite", "tsql"])
def test_se_detiene_en_el_primer_nivel_con_ese_cargo(model: SemanticModel, dialect: str) -> None:
    asked: list[str] = []

    def run(sql: str) -> list[str]:
        asked.append(sql)
        return ["Gerente regional"] if "n2." in sql else []

    path = join_path(model, "facturas", ITEM, PARENT, dialect, run)

    assert path == (
        "JOIN empleados AS n0 ON facturas.empleado_id = n0.id "
        "JOIN empleados AS n1 ON n0.jefe_id = n1.id "
        "JOIN empleados AS n2 ON n1.jefe_id = n2.id"
    )
    assert len(asked) == 3


def test_si_no_aparece_no_insiste(model: SemanticModel) -> None:
    asked: list[str] = []

    def run(sql: str) -> list[str]:
        asked.append(sql)
        return []

    assert join_path(model, "facturas", ITEM, PARENT, "sqlite", run) is None
    assert len(asked) == MAX_LEVELS


def test_sin_una_relacion_directa_no_se_cuenta(model: SemanticModel) -> None:
    def run(sql: str) -> list[str]:
        raise AssertionError(sql)

    assert join_path(model, "pagos", ITEM, PARENT, "sqlite", run) is None


DIRECT = (
    "SELECT e.nombre, SUM(f.total) FROM facturas f JOIN empleados e ON f.empleado_id = e.id "
    "WHERE e.cargo = 'Gerente regional' GROUP BY e.nombre"
)
CLIMBED = (
    "SELECT g.nombre, SUM(f.total) FROM facturas f JOIN empleados e ON f.empleado_id = e.id "
    "JOIN empleados g ON e.jefe_id = g.id WHERE g.cargo = 'Gerente regional' GROUP BY g.nombre"
)


def test_ve_el_cargo_filtrado_sin_subir_por_la_jerarquia(model: SemanticModel) -> None:
    assert unclimbed_levels(DIRECT, model, "sqlite") == [("facturas", ITEM)]


@pytest.mark.parametrize(
    "sql", [CLIMBED, "SELECT COUNT(*) FROM empleados WHERE cargo = 'Gerente regional'", "SELECT ("]
)
def test_no_discute_un_sql_que_sube_o_que_solo_mira_empleados(
    model: SemanticModel, sql: str
) -> None:
    assert unclimbed_levels(sql, model, "sqlite") == []
