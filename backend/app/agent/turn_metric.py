"""Cifras predefinidas: arma y ejecuta la consulta del catálogo."""

import logging
from collections.abc import Generator, Iterator

from app.agent.answer import Outcome as _Outcome
from app.agent.events import (
    Event,
)
from app.agent.measures import unmeasured_column
from app.agent.plan import Plan
from app.agent.planner import PlannerError, plan_question
from app.agent.turn_free_sql import FreeSqlSteps
from app.agent.turn_period import PeriodSteps, _comparison_skipped
from app.agent.turn_state import _GUARD_OK, _Ask, _AskOrSql, _Fail, _Run, _step, _Turn
from app.engine.builder import BuilderError, OrderTerm, build_sql
from app.engine.catalog import (
    Catalog,
    CatalogError,
    VerifiedPlan,
)
from app.engine.summary import plan_for_summary, route_summary

logger = logging.getLogger(__name__)

_NO_PERIOD = "Esta cifra no depende de un período"
_REPLAN = "La primera interpretación no encajaba con los datos: se reintenta"
_NO_METRIC = "Ninguna cifra predefinida responde: se arma una consulta a la medida"


class MetricSteps(FreeSqlSteps, PeriodSteps):
    """Pasos de una pregunta que responde una métrica del modelo."""

    # -- ruta del catálogo

    def _metric(self, t: _Turn, plan: Plan) -> Iterator[Event]:
        assert plan.metric is not None
        yield _step("verify", "running")
        if reason := self._other_figure(t.question, plan.metric):
            retry = _Fail("verify", "invalid_plan", reason)
            try:
                plan = yield from self._replan(t, plan, retry)
            except _Fail as fail:
                if fail is not retry:
                    raise  # si la IA no da otro plan, sigue el que había
            if plan.intent == "sql":
                yield _step("verify", "done", _NO_METRIC)
                yield from self._free_sql(t, plan)
                return
        try:
            verified = self._verify(plan, t.question, t.prior_plan)
        except _Fail as fail:
            if fail.code != "invalid_plan" or fail.step != "verify":
                raise
            plan = yield from self._replan(t, plan, fail)
            if plan.intent != "sql":
                yield _step("verify", "running")
                try:
                    verified = self._verify(plan, t.question, t.prior_plan)
                except _Ask:
                    t.last_plan = plan.model_dump(mode="json")
                    raise
        except _AskOrSql as ask:
            t.last_plan = plan.model_dump(mode="json")
            retry = _Fail("verify", "invalid_plan", ask.reason)
            try:
                plan = yield from self._replan(t, plan, retry)
            except _Fail as fail:
                if fail is not retry:
                    raise
                raise ask from None
            if plan.intent != "sql":
                raise ask from None
        except _Ask:
            t.last_plan = plan.model_dump(mode="json")  # queda pendiente para la respuesta
            raise
        if plan.intent == "sql":
            # Ninguna métrica responde (p. ej., un modelo recién conectado): consulta a la medida.
            yield _step("verify", "done", _NO_METRIC)
            yield from self._free_sql(t, plan)
            return
        t.last_plan = plan.model_dump(mode="json")
        yield _step("verify", "done", verified.metric.label)

        yield _step("period", "running")
        period = self._period(t, plan, verified.metric)
        if period is not None:
            yield _step("period", "done", period.label)
        else:
            yield _step("period", "done", _NO_PERIOD)

        yield _step("build", "running")
        decision = route_summary(
            self.model, verified, period=period, time_grain=plan.time_grain, role=self.role
        )
        target = verified
        if decision.table is not None:
            target = plan_for_summary(self.model, verified, decision.table)
        try:
            query = build_sql(
                self.model,
                target,
                self.dialect,
                period=period,
                time_grain=plan.time_grain,
                order_by=_order_terms(plan, verified),
                limit=plan.limit,
            )
        except BuilderError as exc:
            raise _Fail("build", "invalid_plan", exc.message) from exc
        t.tables = [decision.table or verified.metric.table]
        logger.info("Enrutamiento a tablas resumidas: %s", decision.reason)
        yield _step("build", "done", decision.explanation)

        filters = self._filters_applied(verified, period)
        t.sql_candidate = query.sql
        t.run = _Run("catalog", "rejected", query.sql, decision.table, filters)
        outcome = _Outcome(metric=verified.metric, period=period)

        wants_comparison = plan.compare_previous
        if wants_comparison:
            reason = _comparison_skipped(plan, verified, period, self.datasource.execute)
            if reason is not None:
                wants_comparison = False
                yield _step("compare", "warning", reason)

        if wants_comparison and period is not None:
            yield from self._compare(t, verified, period, outcome)
        else:
            yield _step("guard", "running")
            guarded = self._validate(t, query.sql)
            if not guarded.allowed:
                raise self._rejection(guarded)
            yield _step("guard", "done", _GUARD_OK)
            assert guarded.sql is not None
            yield self._sql_event(t, guarded.sql, period, verified.metric.name)
            yield from self._execute(t, guarded.sql, outcome)
        yield from self._answer(t, outcome)

    def _replan(self, t: _Turn, plan: Plan, fail: _Fail) -> Generator[Event, None, Plan]:
        """Un solo reintento: el planificador recibe el plan rechazado y el error exacto."""
        if self.saved_plan is not None:
            raise fail
        logger.info("Plan rechazado al verificar, se pide otro: %s", fail.message)
        yield _step("replan", "warning", _REPLAN)
        llm = self._llm("planner")
        try:
            result = plan_question(
                llm,
                self.model,
                t.question,
                now=self.now(),
                history=t.history,
                last_plan=t.prior_plan,
                privacy=self.privacy,
                role=self.role,
                facts=self._question_facts(t),
                rejected=(plan, fail.message),
            )
        except PlannerError as exc:
            code = "invalid_plan" if exc.kind == "invalid_plan" else "provider_error"
            raise _Fail("replan", code, exc.message) from exc
        t.usage += result.usage
        new = result.plan
        usable = (new.intent == "metric" and new.metric) or (new.intent == "sql" and new.sql)
        if not usable:
            raise fail  # el reintento no dio un plan útil: termina con el error original
        t.plan = new.model_dump(mode="json")
        return new

    def _other_figure(self, question: str, name: str) -> str | None:
        """Por qué la métrica no responde la pregunta, si pide una columna que ninguna mide."""
        if self.saved_plan is not None:
            return None
        try:
            metric = Catalog(self.model).find_metric(name)
        except CatalogError:
            return None  # lo explica la verificación
        found = unmeasured_column(question, metric, self.model, self.role)
        if found is None:
            return None
        term, field = found
        return (
            f"La pregunta pide «{term}» («{field}») y la métrica «{metric.name}» mide otra cosa. "
            'Ninguna métrica usa esa columna: responde con `intent = "sql"`'
        )


def _order_terms(plan: Plan, verified: VerifiedPlan) -> list[OrderTerm]:
    if plan.order is None:
        return []
    by = plan.order.by
    metric = verified.metric
    if by in (metric.name, metric.label, "valor"):
        key = "valor"
    elif by == "periodo":
        key = "periodo"
    else:
        key = by
    return [OrderTerm(key, plan.order.direction == "desc")]
