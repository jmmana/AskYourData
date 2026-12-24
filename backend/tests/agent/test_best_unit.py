"""«¿Qué día…?» se responde con el día completo, en cualquier base."""

import pytest

from app.agent.best_unit import by_day, single_record
from app.semantic.schema import SemanticModel


def _model() -> SemanticModel:
    def col(name: str, role: str) -> dict[str, str]:
        return {"name": name, "role": role}

    return SemanticModel.model_validate(
        {
            "version": 1,
            "name": "hospital",
            "dialect": "sqlite",
            "tables": [
                {
                    "name": "Admissions",
                    "primary_key": ["AdmissionID"],
                    "columns": [
                        col("AdmissionID", "id"),
                        col("AdmittedOn", "time"),
                        col("Cost", "measure"),
                        col("Ward", "dimension"),
                    ],
                },
                {
                    "name": "Calls",
                    "primary_key": ["CallID"],
                    "columns": [
                        col("CallID", "id"),
                        {**col("StartedAt", "time"), "type": "TIMESTAMP"},
                        {**col("Logged", "dimension"), "type": "TEXT"},
                        {**col("Due", "time"), "type": "DATE"},
                    ],
                },
                {
                    "name": "DailyCensus",
                    "primary_key": ["Day"],
                    "columns": [col("Day", "time"), col("Patients", "measure")],
                },
            ],
        }
    )


BEST = "¿Qué día se facturó más?"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT AdmittedOn, Cost FROM Admissions ORDER BY Cost DESC LIMIT 1",
        "SELECT a.AdmittedOn AS d, a.Cost AS v FROM Admissions a ORDER BY v DESC LIMIT 1",
        "SELECT AdmittedOn, Cost FROM Admissions ORDER BY 2 DESC LIMIT 1",
        "SELECT AdmittedOn, MAX(Cost) FROM Admissions",
    ],
)
def test_un_registro_suelto_no_es_el_mejor_dia(sql: str) -> None:
    found = single_record(sql, _model(), BEST, "sqlite")
    assert found is not None and "«Cost»" in found


def test_top_de_sql_server() -> None:
    sql = "SELECT TOP 1 AdmittedOn, Cost FROM Admissions ORDER BY Cost DESC"
    assert single_record(sql, _model(), "Which month was the best?", "tsql") is not None


@pytest.mark.parametrize(
    ("question", "sql"),
    [
        # Ya agrupa.
        (
            BEST,
            "SELECT AdmittedOn, SUM(Cost) v FROM Admissions GROUP BY AdmittedOn "
            "ORDER BY v DESC LIMIT 1",
        ),
        # Un único registro, dicho con MAX por día.
        (
            BEST,
            "SELECT AdmittedOn, MAX(Cost) v FROM Admissions GROUP BY AdmittedOn "
            "ORDER BY v DESC LIMIT 1",
        ),
        # Un registro concreto, no el total del día.
        *(
            (q, "SELECT AdmittedOn, Cost FROM Admissions ORDER BY Cost DESC LIMIT 1")
            for q in ("¿Qué día se recibió el pago más alto?", "What day was the largest payment?")
        ),
        # Un registro por día: la fecha es la llave.
        (BEST, "SELECT Day, Patients FROM DailyCensus ORDER BY Patients DESC LIMIT 1"),
        # El último registro, no el mayor.
        (
            "¿Qué día fue el último ingreso?",
            "SELECT AdmittedOn FROM Admissions ORDER BY AdmittedOn DESC LIMIT 1",
        ),
        (
            "¿Qué día fue el último ingreso?",
            "SELECT AdmittedOn FROM Admissions ORDER BY AdmissionID DESC LIMIT 1",
        ),
        # No pregunta por una unidad de tiempo.
        ("La admisión más cara", "SELECT AdmittedOn, Cost FROM Admissions ORDER BY Cost LIMIT 1"),
        # La subconsulta ya da una fila por día.
        (
            BEST,
            "SELECT d, v FROM (SELECT AdmittedOn d, SUM(Cost) v FROM Admissions "
            "GROUP BY AdmittedOn) x ORDER BY v DESC LIMIT 1",
        ),
        (BEST, "SELECT FROM"),
    ],
)
def test_no_toca_lo_que_ya_responde(question: str, sql: str) -> None:
    assert single_record(sql, _model(), question, "sqlite") is None


def test_un_registro_por_dia_no_es_uno_por_mes() -> None:
    sql = "SELECT Day, Patients FROM DailyCensus ORDER BY Patients DESC LIMIT 1"
    assert single_record(sql, _model(), "¿Cuál fue el mejor mes?", "sqlite") is not None


def test_highest_sales_es_el_total_del_dia() -> None:
    sql = "SELECT AdmittedOn, Cost FROM Admissions ORDER BY Cost DESC LIMIT 1"
    assert single_record(sql, _model(), "What day had the highest sales?", "sqlite") is not None


CALLS = "¿Qué día hubo más llamadas?"


@pytest.mark.parametrize(
    ("dialect", "sql", "expected"),
    [
        (
            "sqlite",
            "SELECT StartedAt, COUNT(*) FROM Calls GROUP BY StartedAt ORDER BY 2 DESC LIMIT 1",
            "SELECT DATE(StartedAt) AS StartedAt, COUNT(*) FROM Calls GROUP BY DATE(StartedAt) "
            "ORDER BY 2 DESC LIMIT 1",
        ),
        (
            "postgres",
            "SELECT c.StartedAt AS d, COUNT(*) FROM Calls AS c GROUP BY d ORDER BY 2 DESC",
            "SELECT CAST(c.StartedAt AS DATE) AS d, COUNT(*) FROM Calls AS c GROUP BY d "
            "ORDER BY 2 DESC",
        ),
        (
            "sqlite",
            "SELECT Logged, COUNT(*) FROM Calls WHERE Logged >= '2025-01-01' GROUP BY 1",
            "SELECT DATE(Logged) AS Logged, COUNT(*) FROM Calls WHERE Logged >= '2025-01-01' "
            "GROUP BY 1",
        ),
    ],
)
def test_agrupa_por_dia_y_no_por_instante(dialect: str, sql: str, expected: str) -> None:
    assert by_day(sql, _model(), CALLS, dialect) == expected


@pytest.mark.parametrize(
    ("question", "sql"),
    [
        (CALLS, "SELECT Due, COUNT(*) FROM Calls GROUP BY Due"),  # ya es un día
        (CALLS, "SELECT Logged, COUNT(*) FROM Calls GROUP BY Logged"),  # un texto cualquiera
        ("Llamadas por hora", "SELECT StartedAt, COUNT(*) FROM Calls GROUP BY StartedAt"),
        (CALLS, "SELECT DATE(StartedAt), COUNT(*) FROM Calls GROUP BY DATE(StartedAt)"),
    ],
)
def test_no_cambia_otras_agrupaciones(question: str, sql: str) -> None:
    assert by_day(sql, _model(), question, "sqlite") == sql
