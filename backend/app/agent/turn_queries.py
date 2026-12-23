"""Consultas del turno: revisarlas con el guardián, ejecutarlas y contar qué se aplicó."""

import time
from collections.abc import Iterator
from typing import Any

from app.agent.answer import Outcome as _Outcome
from app.agent.events import (
    Event,
    PeriodData,
    ResultData,
    SqlData,
)
from app.agent.sql_diagram import describe_sql
from app.agent.turn_base import TurnBase
from app.agent.turn_state import _ExecError, _Fail, _ms, _step, _Turn
from app.engine.catalog import (
    VerifiedPlan,
)
from app.engine.executor import (
    QueryExecutionError,
    QueryResult,
    QueryTimeoutError,
)
from app.engine.guard import (
    GuardResult,
    check_sql,
)
from app.engine.guard import UnknownRoleError as GuardRoleError
from app.engine.periods import PeriodRange
from app.semantic.schema import Metric

_SQL_ONLY = "Esta fuente no ejecuta consultas"


class QuerySteps(TurnBase):
    """Pasos que tocan la fuente de datos."""

    # -- validación y ejecución

    def _validate(self, t: _Turn, sql: str, *, record: bool = True) -> GuardResult:
        """Pasa `sql` por el guardián y deja en `t.run` el SQL final o el rechazado."""
        run = t.run
        assert run is not None
        if record:
            run.sql_final, run.status = sql, "rejected"
        try:
            result = check_sql(
                sql,
                self.model,
                self.datasource,
                self.version,
                self.role,
                cache=self.guard_cache,
                context=self.context,
            )
        except GuardRoleError as exc:
            raise _Fail("guard", "unknown_role", str(exc), recoverable=False) from exc
        if record and result.allowed:
            run.sql_final, run.status = result.sql, "ok"
            t.tables = list(result.tables)
        return result

    @staticmethod
    def _rejection(guarded: GuardResult, step: str = "guard") -> _Fail:
        message = "; ".join(v.message for v in guarded.violations) or "El SQL fue rechazado."
        code = "user_config" if guarded.user_config_problem else "sql_rejected"
        return _Fail(step, code, message, recoverable=False)

    def _search_values(self, sql: str) -> list[str]:
        """Búsqueda de entidades: pasa por el guardián (y el filtro de rol) antes de ejecutarse."""
        try:
            guarded = check_sql(
                sql,
                self.model,
                self.datasource,
                self.version,
                self.role,
                cache=self.guard_cache,
                context=self.context,
            )
        except GuardRoleError as exc:
            raise _Fail("verify", "unknown_role", str(exc), recoverable=False) from exc
        if not guarded.allowed or guarded.sql is None:
            raise self._rejection(guarded, "verify")
        try:
            result, _ = self._run_query(guarded.sql)
        except _ExecError as exc:
            raise _Fail("verify", "execution_error", exc.message) from exc
        return [str(row[0]) for row in result.rows if row and row[0] is not None]

    def _run_query(self, sql: str) -> tuple[QueryResult, int]:
        started = time.perf_counter()
        try:
            result = self.query_executor.execute_sync(
                str(self.datasource.id),
                self.url,
                self.dialect,
                sql,
                execute=self.datasource.execute,
                max_rows=self.datasource.max_rows,
                timeout_seconds=self.datasource.timeout_seconds,
            )
        except QueryTimeoutError as exc:
            raise _ExecError(str(exc), timed_out=True) from exc
        except QueryExecutionError as exc:
            raise _ExecError(str(exc)) from exc
        return result, _ms(time.perf_counter() - started)

    def _execute(self, t: _Turn, sql: str, outcome: _Outcome) -> Iterator[Event]:
        assert t.run is not None
        if not self.datasource.execute:
            outcome.executed = False
            yield _step("execute", "warning", _SQL_ONLY)
            return
        yield _step("execute", "running")
        try:
            result, elapsed = self._run_query(sql)
        except _ExecError as exc:
            t.run.status = "error"
            raise _Fail("execute", "execution_error", exc.message, timed_out=exc.timed_out) from exc
        # El guardián ya pone `LIMIT max_rows`: llegar a ese número es llegar al límite.
        truncated = result.truncated or len(result.rows) >= self.datasource.max_rows
        outcome.columns, outcome.rows = result.columns, result.rows
        outcome.truncated = truncated
        t.run.row_count, t.run.elapsed_ms = len(result.rows), elapsed
        notes = list(result.warnings)
        if truncated:
            notes.append(row_limit_note(len(result.rows)))
        yield _step("execute", "warning" if notes else "done", "; ".join(notes) or None)
        yield Event(
            ResultData(
                columns=result.columns,
                rows=result.rows,
                row_count=len(result.rows),
                truncated=truncated,
                elapsed_ms=elapsed,
                **self._figures(outcome.metric),
            )
        )

    # -- salidas

    def _figures(self, metric: Metric | None) -> dict[str, Any]:
        """Formato de las cifras de un resultado; la moneda, solo si la métrica es dinero."""
        kind = metric.format if metric else None
        settings = self.model.settings
        return {
            "format": kind,
            "currency": settings.currency if kind == "currency" else None,
            "locale": settings.locale,
        }

    def _sql_event(
        self, t: _Turn, sql: str, period: PeriodRange | None, metric: str | None = None
    ) -> Event:
        assert t.run is not None
        applied = t.run.filters_applied
        flat = [*applied.get("metric", []), *applied.get("request", [])]
        flat += [*applied.get("period", []), *applied.get("role", [])]
        period_data = None
        if period is not None:
            period_data = PeriodData(
                label=period.label,
                start=period.start.isoformat(),
                end_exclusive=period.end_exclusive.isoformat(),
            )
        return Event(
            SqlData(
                sql=sql,
                dialect=self.dialect,
                origin=t.run.origin,
                summary_table=t.run.summary_table,
                filters_applied=flat,
                period=period_data,
                metric=metric,
                diagram=describe_sql(sql, self.dialect, self.model),
            )
        )

    def _filters_applied(
        self, verified: VerifiedPlan, period: PeriodRange | None
    ) -> dict[str, list[str]]:
        metric = verified.metric
        applied: dict[str, list[str]] = {
            "metric": list(metric.filters),
            "request": [f"{f.field} {f.op} {f.value!r}" for f in verified.filters],
        }
        if period is not None:
            column = metric.time_column
            bounds = f"{column} >= {period.start} AND {column} < {period.end_exclusive}"
            applied["period"] = [bounds]
        applied["role"] = self._role_filters()["role"]
        return applied


def row_limit_note(count: int) -> str:
    """Aviso del paso de ejecución cuando el resultado llegó al máximo de filas de la fuente."""
    # Como `Intl` en español: 1000 sin separador, 10.000 con punto.
    filas = f"{count:,}".replace(",", ".") if count >= 10_000 else str(count)
    return f"Se muestran {filas} filas, el límite de esta fuente"
