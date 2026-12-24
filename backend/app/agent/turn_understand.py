"""Entender la pregunta: el plan que propone la IA y el tope de aclaraciones."""

from collections.abc import Generator

from app.agent.clarify import (
    apply_reply,
    assumed_period_note,
    should_assume_default,
)
from app.agent.events import (
    Event,
)
from app.agent.plan import Intent, Plan
from app.agent.planner import PlannerError, plan_question
from app.agent.turn_state import _Ask, _Fail, _step, _Turn
from app.agent.turn_values import ValueSteps
from app.agent.unknown_values import apply_value_reply
from app.engine.catalog import (
    Catalog,
    CatalogError,
)
from app.engine.dialects import SQLGLOT_DIALECT

# Detalles de los pasos: frases cortas para quien pregunta, sin códigos internos, nombres de
# tablas, reglas ni mensajes de la base. Lo técnico va al plan, a `QUERY_RUN` o al log.
_INTENTS: dict[Intent, str] = {
    "metric": "Pregunta por una cifra",
    "sql": "Necesita una consulta a la medida",
    "clarify": "Falta un dato para responder",
    "explain": "Pide una explicación",
    "out_of_scope": "No se puede hacer con estos datos",
}


class UnderstandSteps(ValueSteps):
    """Pasos que convierten la pregunta en un plan."""

    def _resume(self, t: _Turn) -> Plan | None:
        """Si el usuario responde una aclaración, completa el plan pendiente sin volver a la IA."""
        if t.pending is None or t.prior_plan is None:
            return None
        if t.prior_plan.intent == "sql":
            dialect = SQLGLOT_DIALECT[self.dialect]
            return apply_value_reply(t.prior_plan, t.pending, t.question, self.model, dialect)
        return apply_reply(
            t.prior_plan, t.pending, t.question, self.model, self.period_config, self.now()
        )

    def _understand(self, t: _Turn) -> Generator[Event, None, Plan]:
        yield _step("understand", "running")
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
            )
        except PlannerError as exc:
            code = "invalid_plan" if exc.kind == "invalid_plan" else "provider_error"
            raise _Fail("understand", code, exc.message) from exc
        except ValueError as exc:  # rol que el modelo semántico no define
            raise _Fail("understand", "unknown_role", str(exc), recoverable=False) from exc
        t.usage += result.usage
        t.plan = result.plan.model_dump(mode="json")
        for notice in self._notices(llm):
            yield _step("understand", "warning", notice)
        yield _step("understand", "done", _INTENTS[result.plan.intent])
        return result.plan

    def _cap_clarification(self, t: _Turn, plan: Plan) -> Plan:
        """Máximo 2 aclaraciones seguidas: después se usa el `default_period` de la métrica."""
        clarification = plan.clarification
        assert clarification is not None
        if plan.metric:
            try:
                metric = Catalog(self.model).find_metric(plan.metric)
            except CatalogError:
                metric = None
            if metric is not None and should_assume_default(t.previous_clarifications, metric):
                assert metric.default_period is not None
                t.notes.append(assumed_period_note(metric.default_period))
                return plan.model_copy(
                    update={
                        "intent": "metric",
                        "metric": metric.name,
                        "clarification": None,
                        "period_text": metric.default_period,
                    }
                )
        t.last_plan = plan.model_dump(mode="json")
        raise _Ask(clarification.question, clarification.options, clarification.slot)
