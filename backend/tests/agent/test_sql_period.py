"""El SQL de la IA tiene que usar el período que pide la pregunta."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from app.agent.sql_period import asked_period, period_problem
from app.engine.periods import PeriodConfig

NOW = datetime(2026, 11, 25, 15, 30, tzinfo=UTC)
CONFIG = PeriodConfig()
EVALS = Path(__file__).parents[3] / "evals"


@pytest.mark.parametrize(
    ("question", "sql"),
    [
        ("Cumplimiento de la meta en octubre", "SELECT 1 FROM t WHERE mes = '2025-10-01'"),
        ("Ticket por campaña el año pasado", "SELECT AVG(total) FROM facturas"),
        ("Average ticket by campaign last year", "SELECT AVG(total) FROM facturas"),
    ],
)
def test_avisa_si_falta_el_periodo_o_es_otro_anio(question: str, sql: str) -> None:
    assert "período" in (period_problem(question, sql, CONFIG, NOW) or "")


@pytest.mark.parametrize(
    ("question", "sql"),
    [
        ("Metas de octubre", "SELECT 1 FROM t WHERE mes = '2026-10-01'"),
        ("Clientes de este mes", "SELECT 1 FROM t WHERE f >= DATE('now', 'start of month')"),
        ("¿Cuántos productos hay hoy?", "SELECT COUNT(*) FROM productos"),
        ("Productos de más de 2000 pesos", "SELECT nombre FROM productos WHERE precio > 2000"),
        ("Clientes que compraron en 2024 y no en 2025", "SELECT 1"),  # dos períodos: no se opina
    ],
)
def test_no_discute_lo_que_puede_estar_bien(question: str, sql: str) -> None:
    assert period_problem(question, sql, CONFIG, NOW) is None


def test_cita_la_forma_corta() -> None:
    asked = asked_period("Ventas del mes pasado en Bogotá", CONFIG, NOW)
    assert asked is not None and asked[0] == "mes pasado"


def test_ninguna_consulta_de_los_sets_dorados_se_rechaza() -> None:
    checked = 0
    for path in EVALS.glob("*/casos/*.yaml"):
        for case in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            sql = (case.get("expect") or {}).get("sql")
            if sql:
                checked += 1
                assert period_problem(case["question"], sql, CONFIG, NOW) is None, case["id"]
    assert checked > 100
