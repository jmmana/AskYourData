"""Los niveles entre una métrica y un cargo se cuentan en la base, no los adivina la IA."""

from pathlib import Path

import pytest
import yaml

from app.agent.hierarchy import MAX_LEVELS, climb, join_path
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


QUESTION = "Ventas por gerente regional"


def _third_level(sql: str) -> list[str]:
    return ["Gerente regional"] if "n2." in sql else []


@pytest.mark.parametrize("sql", [DIRECT, DIRECT.replace("WHERE e.cargo = 'Gerente regional' ", "")])
def test_sube_hasta_el_nivel_y_conserva_el_alias(model: SemanticModel, sql: str) -> None:
    assert climb(sql, model, QUESTION, "sqlite", _third_level) == (
        "SELECT e.nombre, SUM(f.total) FROM facturas AS f "
        "JOIN empleados AS n0 ON f.empleado_id = n0.id JOIN empleados AS n1 ON n0.jefe_id = n1.id "
        "JOIN empleados AS e ON n1.jefe_id = e.id "
        "WHERE e.cargo = 'Gerente regional' GROUP BY e.nombre"
    )


@pytest.mark.parametrize(
    ("sql", "question"),
    [
        (CLIMBED, QUESTION),
        ("SELECT COUNT(*) FROM empleados WHERE cargo = 'Gerente regional'", QUESTION),
        ("SELECT (", QUESTION),
        (DIRECT, "¿Cuánto vendió Ana, gerente regional?"),
        (DIRECT.replace("e.nombre", "nombre"), QUESTION),
        (
            DIRECT.replace("WHERE", "JOIN sucursales s ON s.id = e.sucursal_id WHERE"),
            QUESTION,
        ),
    ],
)
def test_no_toca_lo_que_no_entiende_con_certeza(
    model: SemanticModel, sql: str, question: str
) -> None:
    assert climb(sql, model, question, "sqlite", _third_level) == sql


def test_da_igual_por_que_tabla_empiece_la_consulta(model: SemanticModel) -> None:
    start = "facturas f JOIN empleados e ON"
    sql = DIRECT.replace(start, "empleados e JOIN facturas f ON")
    assert sql != DIRECT
    assert climb(sql, model, QUESTION, "sqlite", _third_level) == climb(
        DIRECT, model, QUESTION, "sqlite", _third_level
    )
    left = DIRECT.replace(start, "empleados e LEFT JOIN facturas f ON")
    assert climb(left, model, QUESTION, "sqlite", _third_level) == left


def test_quien_vende_ya_esta_en_su_nivel(model: SemanticModel) -> None:
    sql = DIRECT.replace("Gerente regional", "Asesor de ventas")
    question = "Ventas por asesor de ventas"
    assert climb(sql, model, question, "sqlite", lambda _: ["Asesor de ventas"]) == sql
