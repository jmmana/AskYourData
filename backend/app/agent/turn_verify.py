"""Verificación del plan: que las cifras, niveles y filtros sean los que pide la pregunta."""

from dataclasses import replace

from app.agent.ambiguity import ambiguous_metrics
from app.agent.clarify import (
    dimension_question,
    metric_question,
)
from app.agent.dimensions import (
    level_as_filter,
    missing_breakdown,
    ranked_grain,
    unrequested_dimensions,
)
from app.agent.entities import EntityQuestion, resolve_filters, single_entity_field
from app.agent.hierarchy import asked_level, join_path
from app.agent.metric_filters import contradiction
from app.agent.plan import Plan
from app.agent.turn_queries import QuerySteps
from app.agent.turn_state import _Ask, _AskOrSql, _Fail, _Hidden
from app.engine.catalog import (
    AmbiguousMetricError,
    Catalog,
    CatalogError,
    DimensionNotAllowedError,
    MetricNotAllowedError,
    PlanFilter,
    VerifiedPlan,
    normalize,
)
from app.engine.dialects import SQLGLOT_DIALECT
from app.semantic.schema import Metric


class PlanChecks(QuerySteps):
    """Comprobaciones del plan contra el modelo y los datos."""

    def _verify(
        self, plan: Plan, question: str = "", prior_plan: Plan | None = None
    ) -> VerifiedPlan:
        assert plan.metric is not None
        catalog = Catalog(self.model)
        self._drop_unrequested_dimensions(catalog, plan, question, prior_plan)
        filters = [PlanFilter(f.field, f.op, f.value) for f in plan.filters]
        try:
            self._check_ambiguous(catalog, plan, question, prior_plan)
            verified = catalog.verify(plan.metric, plan.dimensions, filters, self.role)
            if plan.order is not None and not plan.dimensions and plan.time_grain is None:
                # «¿Qué día se vendió más?» ordena días; sin ellos saldría el total del período.
                plan.time_grain = ranked_grain(question)
            self._check_level(catalog, plan, verified, question)
            if reason := _order_problem(plan, verified):
                raise _Fail("verify", "invalid_plan", reason)
            if reason := contradiction(verified.metric, verified.filters):
                raise _Fail("verify", "invalid_plan", reason)
            if self.datasource.execute and verified.filters:
                hidden = catalog.hidden_dimensions(verified.metric, self.role)
                others = [d for d in verified.metric.dimensions if d not in hidden]
                verified = self._single_entities(plan, verified, question, others)
                found = resolve_filters(self.model, verified.filters, self._search_values, others)
                verified = replace(verified, filters=found)
            return verified
        except EntityQuestion as exc:
            ask = exc.question
            raise _Ask(ask.question, ask.options, ask.slot, "verify") from exc
        except AmbiguousMetricError as exc:
            ask = metric_question([catalog.find_metric(name) for name in exc.candidates])
            raise _Ask(ask.question, ask.options, ask.slot, "verify") from exc
        except DimensionNotAllowedError as exc:
            self._check_named_level(catalog, plan, exc, question)
            ask = dimension_question(exc.metric, exc.dimension, exc.allowed)
            if catalog.is_visible_column(exc.dimension, self.role):
                either = _AskOrSql(ask.question, ask.options, ask.slot, "verify")
                either.reason = (
                    f"{exc.message}. Esa columna sí existe en el modelo: responde con "
                    '`intent = "sql"`, con el cálculo y los filtros de la métrica y la unión que '
                    "haga falta"
                )
                raise either from exc
            raise _Ask(ask.question, ask.options, ask.slot, "verify") from exc
        except MetricNotAllowedError as exc:
            raise _Hidden(catalog.find_metric(exc.metric).label) from exc
        except CatalogError as exc:
            raise _Fail("verify", "invalid_plan", exc.message) from exc

    def _check_level(
        self, catalog: Catalog, plan: Plan, verified: VerifiedPlan, question: str
    ) -> None:
        """«Por gerente regional» pide un desglose: como filtro daría un total vacío.

        La IA también puede callar el nivel y desglosar por quien vende. Si la base confirma que
        el nivel está más arriba, ese desglose tampoco responde.
        """
        found = level_as_filter(self.model, verified.filters, question)
        as_filter = found is not None and not verified.dimensions
        if not as_filter:
            found = asked_level(self.model, question)
        if found is None:
            return
        item, parent = found
        try:
            path = self._level_path(verified.metric.table, item, parent)
        except _Fail:
            if as_filter:
                raise
            return  # el rol no ve esa tabla: no se puede comprobar
        if not as_filter and (path is None or path.count("JOIN ") < 2):
            return
        raise self._ask_level(catalog, plan, verified.metric, item, parent, path)

    def _check_named_level(
        self, catalog: Catalog, plan: Plan, exc: DimensionNotAllowedError, question: str
    ) -> None:
        """La IA escribió el nivel como desglose («gerente regional»), que no es una columna."""
        found = asked_level(self.model, question)
        if found is None or normalize(exc.dimension) != normalize(str(found[0].value)):
            return
        item, parent = found
        if not catalog.is_visible_column(item.field, self.role):
            return
        metric = catalog.find_metric(exc.metric)
        plan.dimensions = [d for d in plan.dimensions if d != exc.dimension]
        path = self._level_path(metric.table, item, parent)
        raise self._ask_level(catalog, plan, metric, item, parent, path) from exc

    def _ask_level(
        self,
        catalog: Catalog,
        plan: Plan,
        metric: Metric,
        item: PlanFilter,
        parent: str,
        path: str | None,
    ) -> _AskOrSql:
        """Pide a la IA la consulta que sube hasta ese nivel, y deja el plan sin él."""
        # Si el reintento no da una consulta, se pregunta por otro desglose, ya sin el equivocado.
        table = item.field.partition(".")[0]
        plan.filters = [f for f in plan.filters if (f.field, f.value) != (item.field, item.value)]
        plan.dimensions = [d for d in plan.dimensions if d.partition(".")[0] != table]
        hidden = catalog.hidden_dimensions(metric, self.role)
        allowed = [d for d in metric.dimensions if d not in hidden]
        ask = dimension_question(metric.name, str(item.value), allowed)
        either = _AskOrSql(ask.question, ask.options, ask.slot, "verify")
        either.reason = (
            f'{_level_reason(item, parent, path)}. Responde con `intent = "sql"`, con el cálculo, '
            "los filtros y el período de la métrica"
        )
        return either

    def _level_path(self, table: str, item: PlanFilter, parent: str) -> str | None:
        if not self.datasource.execute:
            return None
        dialect = SQLGLOT_DIALECT[self.dialect]
        return join_path(self.model, table, item, parent, dialect, self._search_values)

    def _single_entities(
        self, plan: Plan, verified: VerifiedPlan, question: str, others: list[str]
    ) -> VerifiedPlan:
        """«La tienda de Bogotá» filtra por tienda aunque la IA haya filtrado por ciudad.

        También cambia el plan: es el que se retoma cuando la persona elige cuál.
        """
        free = [d for d in others if d not in verified.dimensions]
        filters = list(verified.filters)
        for i, item in enumerate(filters):
            field = single_entity_field(self.model, item, question, free, self._search_values)
            if field is not None:
                filters[i] = PlanFilter(field, "contains", item.value)
                changed = {"field": field, "op": "contains"}
                plan.filters[i] = plan.filters[i].model_copy(update=changed)
        # Si la IA filtró por la ciudad y también por la tienda, ahora es el mismo filtro dos
        # veces: la respuesta de la persona cambiaría solo uno y se volvería a preguntar.
        keys = [(f.field, normalize(str(f.value))) for f in filters]
        kept = [i for i, key in enumerate(keys) if key not in keys[:i]]
        plan.filters = [plan.filters[i] for i in kept]
        return replace(verified, filters=tuple(filters[i] for i in kept))

    def _check_ambiguous(
        self, catalog: Catalog, plan: Plan, question: str, prior_plan: Plan | None
    ) -> None:
        """Pregunta si el texto usa una palabra que el modelo asocia a más de una métrica."""
        assert plan.metric is not None
        chosen = catalog.find_metric(plan.metric)
        previous = prior_plan.metric if prior_plan is not None else None
        visible = [m for m in catalog.metrics if catalog.is_metric_allowed(m, self.role)]
        candidates = ambiguous_metrics(visible, chosen, question, previous)
        if candidates:
            ask = metric_question(candidates)
            raise _Ask(ask.question, ask.options, ask.slot, "verify")

    def _drop_unrequested_dimensions(
        self, catalog: Catalog, plan: Plan, question: str, prior_plan: Plan | None
    ) -> None:
        """Quita del plan las dimensiones que la pregunta no nombra y lo deja dicho en el plan.

        Las dimensiones que ya traía el último plan (preguntas de seguimiento) se conservan.
        """
        assert plan.metric is not None
        inherited = prior_plan.dimensions if prior_plan is not None else []
        values = [
            str(value)
            for f in plan.filters
            for value in (f.value if isinstance(f.value, list) else [f.value])
        ]
        removed = unrequested_dimensions(
            catalog, plan.metric, plan.dimensions, question, inherited, values
        )
        if not removed:
            return
        plan.dimensions = [d for d in plan.dimensions if d not in removed]
        missing = missing_breakdown(self.model, catalog.find_metric(plan.metric), question)
        if missing is not None:
            plan.dimensions.append(missing)  # `verify` lo rechaza y la IA lo resuelve con SQL
        note = f"Dimensiones descartadas por no estar en la pregunta: {', '.join(removed)}."
        plan.reasoning = f"{plan.reasoning} {note}".strip()


def _level_reason(item: PlanFilter, parent: str, path: str | None) -> str:
    joins = (
        f"Une así, sin más niveles: {path}. El último alias es ese nivel"
        if path is not None
        else f"Sube uniendo la tabla consigo misma por {parent}, una unión por nivel"
    )
    return (
        f"«{item.value}» no es un filtro: la pregunta pide el desglose, una fila por cada registro "
        f"con {item.field} = '{item.value}'. {joins}: filtra ahí por ese valor. "
        f"Agrupa por el nombre de cada registro de ese nivel, no por {item.field}: "
        "ahí todos valen lo mismo"
    )


def _order_problem(plan: Plan, verified: VerifiedPlan) -> str | None:
    """Por qué no se puede ordenar como dice el plan, o `None`. Deja en `order.by` el nombre exacto.

    «Número de garantías y su costo, ordena por costo» pide dos cifras y una métrica trae una.
    """
    if plan.order is None:
        return None
    by, metric = plan.order.by, verified.metric
    if by in (metric.name, metric.label, "valor"):
        return None
    if by == "periodo" and plan.time_grain is not None:
        return None
    wanted = normalize(by)
    same = [d for d in verified.dimensions if normalize(d) == wanted] or [
        d for d in verified.dimensions if normalize(d.rpartition(".")[2]) == wanted
    ]
    if len(same) == 1:
        plan.order.by = same[0]
        return None
    return (
        f"No se puede ordenar por «{by}»: el resultado solo trae la métrica «{metric.name}» y las "
        "dimensiones del plan. Si la pregunta pide varias cifras, responde con "
        '`intent = "sql"` y calcúlalas todas; si no, ordena por la métrica'
    )
