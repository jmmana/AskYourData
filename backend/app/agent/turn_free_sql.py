"""SQL libre: la consulta a la medida, sus ajustes, sus comprobaciones y su reparación."""

import logging
from collections.abc import Iterator

from app.agent.answer import Outcome as _Outcome
from app.agent.best_unit import by_day, single_record
from app.agent.counts import count_distinct
from app.agent.events import (
    Event,
)
from app.agent.free_sql import RepairError, repair_sql
from app.agent.grouping import ungrouped_column
from app.agent.hidden import hidden_table_term, hidden_term
from app.agent.hierarchy import asked_level, base_tables, climb, level_missing
from app.agent.levels import level_not_listed, level_reason
from app.agent.plan import Plan
from app.agent.planner import local_date
from app.agent.ratios import real_division
from app.agent.sql_labels import mislabeled_name
from app.agent.sql_period import period_problem
from app.agent.sql_values import adjust_sql
from app.agent.turn_answer import AnswerSteps
from app.agent.turn_state import _GUARD_OK, _Fail, _Run, _step, _Turn
from app.agent.turn_verify import PlanChecks
from app.engine.dialects import SQLGLOT_DIALECT
from app.engine.guard import (
    MISLABELED,
    MISMATCHED_KEYS,
    REPEATED_MEASURE,
    UNGROUPED,
    WRONG_LEVEL,
    GuardResult,
    Violation,
)
from app.engine.joins import mismatched_keys, repeated_measure

logger = logging.getLogger(__name__)

_HIDDEN_STEP = "La pregunta pide un dato oculto: no se consulta"
_HIDDEN = (
    "No puedo mostrar ese dato ({term}): está oculto en esta fuente. Puedo responder con el resto "
    "de los datos disponibles."
)
_PERIOD_UNSURE = (
    "Revisa las fechas en el SQL: no pude confirmar que la consulta use el período que pediste."
)
_REPAIR_PROBLEM = {
    "period": "La consulta no usa el período de la pregunta: se intenta corregir",
    "value": "La consulta busca un texto en la columna equivocada: se intenta corregir",
    "unit": "La consulta compara registros sueltos, no períodos completos: se intenta corregir",
    "guard": "La consulta no pasó la revisión de seguridad: se intenta corregir",
    "execute": "La base de datos rechazó la consulta: se intenta corregir",
}


class FreeSqlSteps(PlanChecks, AnswerSteps):
    """Pasos de una pregunta sin cifra predefinida."""

    # -- ruta de SQL libre

    def _free_sql(self, t: _Turn, plan: Plan) -> Iterator[Event]:
        assert plan.sql is not None
        t.last_plan = plan.model_dump(mode="json")
        sql = plan.sql
        t.sql_candidate = sql
        t.run = _Run("llm", "rejected", sql, None, self._role_filters())
        outcome = _Outcome()
        repaired = self.saved_plan is not None  # una pregunta guardada no se repara con IA
        # El período tiene su propio reintento: otra reparación puede haberlo cambiado.
        period_repaired = value_repaired = unit_repaired = repaired
        while True:
            yield _step("guard", "running")
            dialect = SQLGLOT_DIALECT[self.dialect]
            sql = real_division(self._climb(t.question, sql), dialect)
            sql = count_distinct(sql, self.model, t.question, dialect)
            sql = by_day(sql, self.model, t.question, dialect)
            t.last_plan["sql"] = sql  # el plan que queda es el que se ejecuta
            guarded = self._check_measures(t, sql, self._validate(t, sql))
            # El guardián ya rechaza el SQL que usa la columna o la tabla oculta; el que no la usa
            # respondería con otro dato.
            term = None
            if self.saved_plan is None:
                term = hidden_term(t.question, self.model) or hidden_table_term(
                    t.question, self.model, self.role
                )
            if guarded.allowed and term is not None:
                t.run.status = "rejected"
                yield from self._say_hidden(t, "guard", term)
                return
            wrong_period = None
            if guarded.allowed and self.saved_plan is None:
                wrong_period = period_problem(t.question, sql, self.period_config, self.now())
            if guarded.allowed and (wrong_period is None or period_repaired):
                if wrong_period is not None:
                    t.notes.append(_PERIOD_UNSURE)
                guarded = self._adjusted(t, sql, guarded)
                assert guarded.sql is not None
                known, misplaced = self._known_values(t, sql, guarded.sql)
                if known != sql:
                    sql = known
                    continue
                if misplaced is not None and not value_repaired:
                    value_repaired = True
                    yield _step("guard", "warning", _REPAIR_PROBLEM["value"])
                    yield _step("repair", "running")
                    sql = self._repair(t, sql, misplaced)
                    yield _step("repair", "done")
                    continue
                loose = None if unit_repaired else self._single_record(t, sql)
                if loose is not None:
                    unit_repaired = True
                    yield _step("guard", "warning", _REPAIR_PROBLEM["unit"])
                    yield _step("repair", "running")
                    sql = self._repair(t, sql, loose)
                    yield _step("repair", "done")
                    continue
                yield _step("guard", "done", _GUARD_OK)
                yield self._sql_event(t, guarded.sql, None)
                try:
                    yield from self._execute(t, guarded.sql, outcome)
                    break
                except _Fail as fail:
                    if repaired or fail.code != "execution_error" or fail.timed_out:
                        raise
                    stage, problem, notice = "execute", fail.message, _REPAIR_PROBLEM["execute"]
            elif wrong_period is not None:
                stage, problem, notice = "guard", wrong_period, _REPAIR_PROBLEM["period"]
            else:
                if repaired or guarded.user_config_problem:
                    raise self._rejection(guarded)
                problem = "; ".join(v.message for v in guarded.violations)
                stage, notice = "guard", _REPAIR_PROBLEM["guard"]
            # El paso muestra una frase; el mensaje exacto va a la reparación y al log.
            logger.info("Se repara el SQL de la IA (etapa %s): %s", stage, problem)
            yield _step(stage, "warning", notice)
            yield _step("repair", "running")
            if hint := self._level_hint(t.question, sql):
                problem = f"{problem} {hint}"
            sql = self._repair(t, sql, problem)
            for notice in t.fallbacks:
                yield _step("repair", "warning", notice)
            t.fallbacks = []
            if wrong_period is not None:
                period_repaired = True
            else:
                repaired = True
            yield _step("repair", "done")
        yield from self._answer(t, outcome)

    def _say_hidden(self, t: _Turn, step: str, term: str) -> Iterator[Event]:
        """Avisa que se pidió un dato que la persona no puede ver, sin consultar nada."""
        t.last_plan = None
        yield _step(step, "warning", _HIDDEN_STEP)
        t.error_code = "hidden_data"
        yield from self._say(t, _HIDDEN.format(term=term), refused=True)

    def _climb(self, question: str, sql: str) -> str:
        """«Por gerente regional»: si la IA no sube por la jerarquía, lo hace el código."""
        if not self.datasource.execute:
            return sql
        dialect = SQLGLOT_DIALECT[self.dialect]
        return climb(sql, self.model, question, dialect, self._search_values)

    def _single_record(self, t: _Turn, sql: str) -> str | None:
        return single_record(sql, self.model, t.question, SQLGLOT_DIALECT[self.dialect])

    def _level_hint(self, question: str, sql: str) -> str | None:
        """Cómo llegar al nivel de la jerarquía que pide la pregunta, contado en la base."""
        asked = asked_level(self.model, question)
        if asked is None:
            return None
        item, parent = asked
        path = None
        table, dialect = item.field.partition(".")[0], SQLGLOT_DIALECT[self.dialect]
        for base in base_tables(sql, self.model, table, dialect):
            try:
                path = path or self._level_path(base, item, parent)
            except _Fail:
                continue  # el rol no ve esa tabla
        return f"{level_reason(item, parent, path)}."

    def _repair(self, t: _Turn, sql: str, problem: str) -> str:
        """Pide a la IA una corrección con el mensaje exacto del guardián o de la base."""
        llm = self._llm("sql")
        try:
            fixed, usage = repair_sql(
                llm,
                self.model,
                t.question,
                sql,
                problem,
                dialect=self.dialect,
                now=self.now(),
                privacy=self.privacy,
                role=self.role,
            )
        except RepairError as exc:
            raise _Fail("repair", exc.kind, exc.message) from exc
        t.fallbacks = self._notices(llm)
        t.usage += usage
        return fixed

    def _adjusted(self, t: _Turn, sql: str, guarded: GuardResult) -> GuardResult:
        """El SQL con valores reales y la fecha de hoy, validado otra vez; si no, el que ya pasó.

        `t.last_plan` conserva el original: una pregunta guardada se ajusta en cada ejecución. Y
        si la base falla, a la IA se le manda su propio SQL, sin valores leídos de los datos.
        """

        adjusted = adjust_sql(
            sql,
            self.model,
            SQLGLOT_DIALECT[self.dialect],
            local_date(self.model, self.now()),
            self._search_or_nothing if self.datasource.execute else None,
        )
        if adjusted == sql:
            return guarded
        checked = self._validate(t, adjusted)
        return checked if checked.allowed else self._validate(t, sql)

    def _check_measures(self, t: _Turn, sql: str, guarded: GuardResult) -> GuardResult:
        """Rechaza el SQL de la IA con una unión que da una cifra falsa.

        Solo aplica al SQL libre: las métricas del catálogo son definiciones oficiales.
        """
        if not guarded.allowed:
            return guarded
        assert t.run is not None
        dialect = SQLGLOT_DIALECT[self.dialect]
        if keys := mismatched_keys(sql, self.model, dialect):
            t.run.sql_final, t.run.status = sql, "rejected"
            message = (
                f"La consulta une «{keys.left}» con «{keys.right}», que identifican cosas "
                "distintas. Une las tablas solo por las relaciones del modelo; si no están "
                "relacionadas directamente, pasa por la tabla intermedia."
            )
            return GuardResult(False, None, guarded.tables, (Violation(MISMATCHED_KEYS, message),))
        if wrong := mislabeled_name(sql, self.model, dialect):
            t.run.sql_final, t.run.status = sql, "rejected"
            message = (
                f"La columna «{wrong.alias}» muestra «{wrong.field}», que no es eso. Une "
                f"«{wrong.table}» por {wrong.key} y usa su columna, también al agrupar."
            )
            return GuardResult(False, None, guarded.tables, (Violation(MISLABELED, message),))
        if loose := ungrouped_column(sql, dialect):
            t.run.sql_final, t.run.status = sql, "rejected"
            message = (
                f"La consulta muestra «{loose}» junto a un total sin agrupar, y así el total es de "
                f"todo y no de cada uno. Agrega GROUP BY {loose} en esa misma consulta."
            )
            return GuardResult(False, None, guarded.tables, (Violation(UNGROUPED, message),))
        if level := level_missing(sql, self.model, t.question, dialect):
            t.run.sql_final, t.run.status = sql, "rejected"
            item, _ = level
            message = (
                f"La pregunta pide el resultado por «{item.value}» y la consulta no usa "
                f"«{item.field.partition('.')[0]}», donde está ese dato."
            )
            return GuardResult(False, None, guarded.tables, (Violation(WRONG_LEVEL, message),))
        asked = asked_level(self.model, t.question)
        if asked is not None and level_not_listed(sql, self.model, asked, dialect):
            t.run.sql_final, t.run.status = sql, "rejected"
            message = (
                f"La pregunta pide una fila por cada registro de «{asked[0].value}» y la consulta "
                f"no la da. Calcula la cifra, muestra su nombre y agrupa por él, no por "
                f"{asked[0].field}."
            )
            return GuardResult(False, None, guarded.tables, (Violation(WRONG_LEVEL, message),))
        found = repeated_measure(sql, self.model, dialect)
        if found is None:
            return guarded
        t.run.sql_final, t.run.status = sql, "rejected"
        message = (
            f"La consulta cuenta «{found.table}.{found.column}» una vez por cada fila de "
            f"«{found.by}», así que la cifra sale inflada. Usa una columna de «{found.by}» que "
            f"mida lo mismo por fila, agrega «{found.table}» antes de unirla o, si solo cuentas "
            "registros, usa COUNT(DISTINCT ...)."
        )
        return GuardResult(False, None, guarded.tables, (Violation(REPEATED_MEASURE, message),))
