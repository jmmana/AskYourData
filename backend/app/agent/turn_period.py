"""Período de la cifra y su comparación con el anterior."""

import logging
import time
from collections.abc import Iterator
from typing import Any

from app.agent.answer import Outcome as _Outcome
from app.agent.clarify import (
    assumed_period_note,
    period_question,
    should_assume_default,
)
from app.agent.events import (
    Event,
    ResultData,
)
from app.agent.plan import Plan
from app.agent.turn_queries import QuerySteps
from app.agent.turn_state import _Ask, _ExecError, _Fail, _ms, _step, _Turn
from app.engine.catalog import (
    VerifiedPlan,
)
from app.engine.compare import CompareError, compare_previous
from app.engine.periods import PeriodRange, resolve_period
from app.semantic.schema import Metric

logger = logging.getLogger(__name__)


class PeriodSteps(QuerySteps):
    """Pasos que resuelven y comparan períodos."""

    def _period(self, t: _Turn, plan: Plan, metric: Metric) -> PeriodRange | None:
        """Resuelve el período con el resolutor determinista; si no se puede, pregunta."""
        text = plan.period_text
        if text and (period := resolve_period(text, self.period_config, self.now())):
            return period
        if not text and not metric.requires_period:
            return None
        if should_assume_default(t.previous_clarifications, metric):
            assert metric.default_period is not None
            period = resolve_period(metric.default_period, self.period_config, self.now())
            if period is not None:
                t.notes.append(assumed_period_note(metric.default_period))
                if t.last_plan is not None:
                    t.last_plan["period_text"] = metric.default_period
                return period
        ask = period_question(metric, text)
        raise _Ask(ask.question, ask.options, ask.slot, "period")

    def _compare(
        self, t: _Turn, verified: VerifiedPlan, period: PeriodRange, outcome: _Outcome
    ) -> Iterator[Event]:
        yield _step("compare", "running")
        guarded_sql: dict[str, str] = {}
        started = time.perf_counter()
        calls = 0

        def execute(sql: str) -> list[list[Any]]:
            nonlocal calls
            guarded = self._validate(t, sql, record=calls == 0)
            calls += 1
            if not guarded.allowed or guarded.sql is None:
                if t.run is not None:
                    t.run.status = "rejected"
                raise self._rejection(guarded, "compare")
            guarded_sql[sql] = guarded.sql
            try:
                result, _ = self._run_query(guarded.sql)
            except _ExecError as exc:
                if t.run is not None:
                    t.run.status = "error"
                raise _Fail("compare", "execution_error", exc.message) from exc
            return result.rows

        try:
            comparison = compare_previous(
                self.model,
                verified,
                self.dialect,
                period,
                execute,
                now=self.now(),
                role=self.role,
            )
        except CompareError as exc:
            raise _Fail("compare", "compare_error", exc.message) from exc
        elapsed = _ms(time.perf_counter() - started)
        assert t.run is not None
        t.run.summary_table = comparison.summary_table
        t.run.status = "ok"
        t.run.row_count = 2
        t.run.elapsed_ms = elapsed
        outcome.comparison = comparison
        outcome.columns = ["periodo", "valor"]
        outcome.rows = [
            [comparison.period.label, comparison.value],
            [comparison.previous_period.label, comparison.previous_value],
        ]
        logger.info("Enrutamiento a tablas resumidas: %s", comparison.summary_reason)
        yield _step("compare", "done", comparison.summary_explanation)
        yield self._sql_event(t, guarded_sql[comparison.sql], period, verified.metric.name)
        yield Event(
            ResultData(
                columns=outcome.columns,
                rows=outcome.rows,
                row_count=2,
                truncated=False,
                elapsed_ms=elapsed,
                **self._figures(outcome.metric),
            )
        )


def _comparison_skipped(
    plan: Plan, verified: VerifiedPlan, period: PeriodRange | None, can_execute: bool
) -> str | None:
    if period is None:
        return "Sin período no hay período anterior con el que comparar"
    if verified.dimensions or plan.time_grain is not None:
        return "La comparación es del total: se omitió por el desglose pedido"
    if not can_execute:
        return "La fuente no ejecuta consultas: no se puede comparar"
    return None
