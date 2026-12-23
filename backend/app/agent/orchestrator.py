"""Orquestador del turno: conduce la pregunta por los estados del agente y emite sus eventos.

Implementa la máquina de estados de docs/FLUJO_CONVERSACIONAL.md#estados-del-agente:
Entender → (Explicar | Aclarar | Verificar → Construir | SQL libre) → Validar → (Reparar) →
Ejecutar → Responder. La IA solo propone el plan y redacta la respuesta; el SQL del catálogo, el
período, el guardián y la ejecución son código (ADR 0001).

`Orchestrator.run` es un generador síncrono de `Event`: el endpoint de chat lo recorre en un hilo
y reenvía cada evento por SSE. Un fallo en cualquier etapa termina con un evento `error`, nunca
con una excepción. Al final del turno se guardan el mensaje del asistente con sus eventos, el
`last_plan` de la conversación y un `QueryRun` (el registro de auditoría), con o sin consulta.
"""

import logging
import time
import uuid
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast

from opentelemetry.trace import Tracer
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.ambiguity import ambiguous_metrics
from app.agent.analysis import AnalysisWriter, facts_payload
from app.agent.answer import AnswerWriter
from app.agent.answer import Outcome as _Outcome
from app.agent.clarify import (
    Pending,
    apply_reply,
    assumed_period_note,
    dimension_question,
    metric_question,
    pending_clarification,
    period_question,
    should_assume_default,
    trailing_clarifications,
)
from app.agent.counts import count_distinct
from app.agent.dimensions import (
    level_as_filter,
    missing_breakdown,
    ranked_grain,
    unknown_breakdown,
    unrequested_dimensions,
)
from app.agent.entities import EntityQuestion, resolve_filters, single_entity_field
from app.agent.events import (
    Analysis,
    AnalysisDelta,
    Answer,
    ClarificationData,
    ErrorData,
    Event,
    Origin,
    PeriodData,
    Reasoning,
    ResultData,
    SqlData,
    Step,
    StepStatus,
    TurnCompleted,
    TurnStarted,
    UsageData,
)
from app.agent.free_sql import RepairError, repair_sql
from app.agent.grouping import ungrouped_column
from app.agent.hidden import hidden_table_term, hidden_term
from app.agent.hierarchy import asked_level, base_tables, climb, join_path, level_missing
from app.agent.measures import unmeasured_column
from app.agent.metric_filters import contradiction
from app.agent.plan import Intent, Plan
from app.agent.planner import PlannerError, Turn, local_date, plan_question
from app.agent.ratios import real_division
from app.agent.sql_diagram import describe_sql
from app.agent.sql_labels import mislabeled_name
from app.agent.sql_period import period_problem
from app.agent.sql_values import adjust_sql
from app.agent.writes import asks_to_write
from app.db.models import Conversation, Datasource, Message, QueryRun, User
from app.engine.builder import BuilderError, OrderTerm, build_sql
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
from app.engine.compare import CompareError, compare_previous
from app.engine.dialects import SQLGLOT_DIALECT, Dialect
from app.engine.executor import (
    QueryExecutionError,
    QueryExecutor,
    QueryResult,
    QueryTimeoutError,
    executor,
)
from app.engine.guard import (
    MISLABELED,
    MISMATCHED_KEYS,
    REPEATED_MEASURE,
    UNGROUPED,
    WRONG_LEVEL,
    GuardCache,
    GuardResult,
    Violation,
    check_sql,
    guards,
)
from app.engine.guard import UnknownRoleError as GuardRoleError
from app.engine.joins import mismatched_keys, repeated_measure
from app.engine.periods import PeriodConfig, PeriodRange, resolve_period
from app.engine.rls import role_row_filters
from app.engine.summary import plan_for_summary, route_summary
from app.llm.gateway import Gateway, ProviderConfig, Usage
from app.llm.privacy import PrivacyGateway, PrivacyLog, parse_level, stored_prompts
from app.llm.routing import LlmClient, Router, TaskGateway
from app.observability import LogScope, Totals, TurnObserver, metrics
from app.security.grants import ViewAs, resolve_access
from app.semantic.context import Privacy
from app.semantic.schema import Metric, SemanticModel

logger = logging.getLogger(__name__)

_HISTORY_WINDOW = 12

_LABELS = {
    "understand": "Entendiendo la pregunta",
    "replan": "Corrigiendo el plan",
    "verify": "Verificando la métrica y los permisos",
    "period": "Resolviendo el período",
    "build": "Construyendo la consulta",
    "guard": "Validando el SQL",
    "repair": "Reparando el SQL",
    "compare": "Comparando con el período anterior",
    "execute": "Ejecutando la consulta",
    "answer": "Redactando la respuesta",
}

# Detalles de los pasos: frases cortas para quien pregunta, sin códigos internos, nombres de
# tablas, reglas ni mensajes de la base. Lo técnico va al plan, a `QUERY_RUN` o al log.
_INTENTS: dict[Intent, str] = {
    "metric": "Pregunta por una cifra",
    "sql": "Necesita una consulta a la medida",
    "clarify": "Falta un dato para responder",
    "explain": "Pide una explicación",
    "out_of_scope": "No se puede hacer con estos datos",
}
_SAVED = "Pregunta guardada: se repite la misma consulta con los datos de hoy"
_RESUMED = "Completa la pregunta anterior con tu respuesta"
_NO_PERIOD = "Esta cifra no depende de un período"
_GUARD_OK = "Consulta revisada: solo lee datos permitidos"
_REPLAN = "La primera interpretación no encajaba con los datos: se reintenta"
_NO_METRIC = "Ninguna cifra predefinida responde: se arma una consulta a la medida"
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
    "guard": "La consulta no pasó la revisión de seguridad: se intenta corregir",
    "execute": "La base de datos rechazó la consulta: se intenta corregir",
}
_SQL_ONLY = "Esta fuente no ejecuta consultas"


def row_limit_note(count: int) -> str:
    """Aviso del paso de ejecución cuando el resultado llegó al máximo de filas de la fuente."""
    # Como `Intl` en español: 1000 sin separador, 10.000 con punto.
    filas = f"{count:,}".replace(",", ".") if count >= 10_000 else str(count)
    return f"Se muestran {filas} filas, el límite de esta fuente"


# --------------------------------------------------------------------------- control interno


class _Ask(Exception):
    """El turno termina pidiendo una aclaración al usuario."""

    def __init__(
        self, question: str, options: Sequence[str], slot: str | None, step: str | None = None
    ) -> None:
        super().__init__(question)
        self.question = question
        self.options = list(options)
        self.slot = slot
        self.step = step


class _AskOrSql(_Ask):
    """Desglose que la métrica no admite pero que sí existe en el modelo: se intenta con SQL.

    Si el reintento no da una consulta, el turno termina con la aclaración.
    """

    reason: str = ""


class _Hidden(Exception):
    """El turno termina avisando que se pidió algo que la persona no puede ver."""

    def __init__(self, term: str) -> None:
        super().__init__(term)
        self.term = term


class _Fail(Exception):
    """El turno termina con un evento `error`; `step` es la etapa que se marca como fallida."""

    def __init__(
        self,
        step: str,
        code: str,
        message: str,
        recoverable: bool = True,
        *,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.step = step
        self.code = code
        self.message = message
        self.recoverable = recoverable
        # Superó el tiempo máximo de la fuente: reparar el SQL no lo arregla.
        self.timed_out = timed_out


class _ExecError(Exception):
    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.timed_out = timed_out


@dataclass
class _Run:
    """Lo que se guarda en `QUERY_RUN`."""

    origin: Origin
    status: Literal["ok", "rejected", "error"]
    sql_final: str | None = None
    summary_table: str | None = None
    filters_applied: dict[str, list[str]] = field(default_factory=dict)
    row_count: int | None = None
    elapsed_ms: int | None = None


@dataclass
class _Turn:
    conversation: Conversation
    question: str
    user_message: Message
    assistant: Message
    history: list[Turn]
    prior_plan: Plan | None
    previous_clarifications: int
    first_call: int = 0  # dónde empiezan las llamadas a la IA de este turno en `privacy_log`
    pending: Pending | None = None
    started: float = field(default_factory=time.perf_counter)
    usage: Usage = field(default_factory=Usage)
    events: list[Event] = field(default_factory=list)
    last_plan: dict[str, Any] | None = None
    run: _Run | None = None
    notes: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)  # tablas de la consulta, para las trazas
    fallbacks: list[str] = field(default_factory=list)  # avisos de respaldo de `_repair`
    text: str = ""  # lo que se guarda como contenido del mensaje del asistente
    plan: dict[str, Any] | None = None  # plan de la IA tal como llegó (auditoría)
    sql_candidate: str | None = None  # SQL antes del guardián (auditoría)
    error_code: str | None = None
    failed: bool = False
    answered: bool = False  # hubo consulta y respuesta: el plan se puede guardar
    analysis_facts: list[dict[str, Any]] | None = None  # hechos del análisis (se persisten)


# --------------------------------------------------------------------------- orquestador


class Orchestrator:
    """Un turno del agente sobre una fuente de datos, con el rol y los atributos del usuario.

    `url` es la URL de la fuente ya descifrada (la descifra quien llama). `context` es
    `{"user": {...}}` (ver `rls.build_user_context`): lo arma el backend, nunca la IA.
    """

    def __init__(
        self,
        session: Session,
        gateway: Gateway | Router,
        datasource: Datasource,
        model: SemanticModel,
        version: int,
        url: str,
        *,
        role: str | None = None,
        context: dict[str, Any] | None = None,
        provider_id: uuid.UUID | None = None,
        api_key_id: uuid.UUID | None = None,
        query_executor: QueryExecutor = executor,
        guard_cache: GuardCache = guards,
        now: datetime | None = None,
        tracer: Tracer | None = None,
        saved_plan: Plan | None = None,
    ) -> None:
        # Pregunta guardada: el turno ejecuta este plan de principio a fin sin llamar a la IA.
        self.saved_plan = saved_plan
        self.tracer = tracer
        self.session = session
        self.gateway = gateway
        self.datasource = datasource
        self.model = model
        self.version = version
        self.url = url
        self.role = role or model.security.default_role
        self.context = context or {}
        self.provider_id = provider_id
        self.api_key_id = api_key_id
        self.query_executor = query_executor
        self.guard_cache = guard_cache
        self._now = now
        self.dialect = cast(Dialect, datasource.dialect)
        self.privacy: Privacy = parse_level(datasource.privacy)
        self.privacy_log = PrivacyLog()
        settings = model.settings
        self.period_config = PeriodConfig(
            timezone=settings.timezone,
            week_starts_on=settings.week_starts_on,
            fiscal_year_start_month=settings.fiscal_year_start_month,
            locale=settings.locale or "es-CO",
        )

    def _llm(self, task: Literal["planner", "sql", "answer", "analysis"]) -> LlmClient:
        """Pasarela de la tarea: con un `Router`, la de su cadena de respaldo."""
        inner = self.gateway.for_task(task) if isinstance(self.gateway, Router) else self.gateway
        return PrivacyGateway(inner, task, self.privacy, self.privacy_log)

    @staticmethod
    def _notices(llm: LlmClient) -> list[str]:
        """Avisos de respaldo ocurridos en `llm` (vacío si no es una pasarela con respaldo)."""
        return llm.take_notices() if isinstance(llm, TaskGateway | PrivacyGateway) else []

    @classmethod
    def for_user(
        cls,
        session: Session,
        gateway: Gateway | Router,
        datasource: Datasource,
        model: SemanticModel,
        version: int,
        url: str,
        user: User,
        *,
        view_as: ViewAs | None = None,
        **kwargs: Any,
    ) -> "Orchestrator":
        """Orquestador con el rol y los atributos del usuario autenticado en la fuente.

        Sin permiso lanza `GrantError` (403); `view_as` solo lo acepta un administrador.
        """
        access = resolve_access(session, user, datasource, model, view_as)
        return cls(
            session,
            gateway,
            datasource,
            model,
            version,
            url,
            role=access.role,
            context=access.context,
            **kwargs,
        )

    def now(self) -> datetime:
        return self._now or datetime.now(UTC)

    # ---------------------------------------------------------------- turno

    def run(self, conversation: Conversation, question: str) -> Iterator[Event]:
        """Recorre el turno y emite sus eventos; `turn.completed` es siempre el último."""
        user = conversation.user_id or conversation.external_user_id
        scope = LogScope(str(conversation.id), str(user) if user else None)
        return scope.wrap(self._run(conversation, question, scope))

    def _run(self, conversation: Conversation, question: str, scope: LogScope) -> Iterator[Event]:
        started = time.perf_counter()
        conversation_id = str(conversation.id)
        try:
            t = self._begin(conversation, question)
        except Exception:
            # Sin turno no hay nada que guardar, pero el cliente recibe igual su burbuja, un error
            # claro y el cierre del turno: nunca una excepción sin manejar.
            logger.exception("No se pudo iniciar el turno en la conversación %s", conversation_id)
            metrics.TURNS.labels("error").inc()
            if not self.session.is_active:  # un flush fallido deja la transacción por deshacer
                self.session.rollback()
            yield from _begin_failed(conversation_id, started)
            return
        observer = self._observer(t, scope)
        persisted = False
        try:
            for event in self._guarded(t):
                if event.type == "sql" and not self._can_view_sql():
                    continue  # el SQL no sale del backend: ni al stream ni al historial
                t.events.append(event)
                self._observe(observer, t, event)
                yield event
            usage = t.usage
            completed = Event(
                TurnCompleted(
                    usage=UsageData(
                        tokens_in=usage.input_tokens,
                        tokens_out=usage.output_tokens,
                        cost_usd=usage.cost_usd or 0.0,
                    ),
                    elapsed_ms=_ms(time.perf_counter() - t.started),
                )
            )
            t.events.append(completed)
            self._persist(t)
            persisted = True
            observer.finish(_totals(t.usage), t.tables)
            yield completed
        finally:
            if not persisted:  # el consumidor cerró el generador: se guarda lo que haya
                self._persist(t)
                observer.finish(_totals(t.usage), t.tables, completed=False)

    def _can_view_sql(self) -> bool:
        """Si el rol del turno puede ver el SQL; sin rol o rol sin declarar, sí (ver ADR 0012)."""
        role = next((r for r in self.model.security.roles if r.name == self.role), None)
        return role is None or role.can_view_sql

    def _observer(self, t: _Turn, scope: LogScope) -> TurnObserver:
        provider = self._audit_provider()
        conversation = t.conversation
        user = conversation.user_id or conversation.external_user_id
        return TurnObserver(
            scope,
            turn_id=str(t.assistant.id),
            conversation_id=str(conversation.id),
            user=str(user) if user else None,
            provider=getattr(provider, "kind", None),
            model=getattr(provider, "model", None),
            role=self.role,
            datasource_id=str(self.datasource.id),
            tracer=self.tracer,
        )

    @staticmethod
    def _observe(observer: TurnObserver, t: _Turn, event: Event) -> None:
        """Traduce los eventos del turno a spans y métricas; nunca interrumpe el turno."""
        try:
            data = event.data
            if isinstance(data, Step):
                observer.step(data.id, data.status, _totals(t.usage), t.tables)
            elif isinstance(data, ErrorData):
                observer.error(data.code)
            elif isinstance(data, ClarificationData):
                observer.clarification()
        except Exception:
            logger.exception("No se pudo registrar la observabilidad del turno")

    def _begin(self, conversation: Conversation, question: str) -> _Turn:
        recent = list(
            reversed(
                self.session.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation.id)
                    .order_by(Message.created_at.desc())
                    .limit(_HISTORY_WINDOW)
                ).all()
            )
        )
        history = [Turn(cast(Literal["user", "assistant"], m.role), m.content) for m in recent]
        # Nada se escribe hasta `_persist`: SQLite admite un solo escritor, y una escritura abierta
        # mientras responde la IA dejaría esperando (y fallando) a los demás turnos.
        asked_at = datetime.now(UTC)
        user_message = Message(
            id=uuid.uuid4(),
            conversation_id=conversation.id,
            role="user",
            content=question,
            created_at=asked_at,
        )
        assistant = Message(
            id=uuid.uuid4(),
            conversation_id=conversation.id,
            role="assistant",
            content="",
            created_at=asked_at + timedelta(microseconds=1),  # el historial ordena por fecha
        )
        return _Turn(
            conversation=conversation,
            question=question,
            user_message=user_message,
            assistant=assistant,
            history=history,
            # Con el plan guardado como anterior, sus dimensiones y su métrica no se discuten.
            prior_plan=self.saved_plan or _load_plan(conversation.last_plan),
            previous_clarifications=trailing_clarifications(recent),
            first_call=len(self.privacy_log.entries),
            pending=pending_clarification(recent),
        )

    def _guarded(self, t: _Turn) -> Iterator[Event]:
        try:
            yield from self._flow(t)
        except _Ask as ask:
            yield from self._ask(t, ask)
        except _Hidden as hidden:
            yield from self._say_hidden(t, "verify", hidden.term)
        except _Fail as fail:
            yield from self._fail(t, fail)
        except Exception:
            logger.exception("Error inesperado en el turno %s", t.assistant.id)
            if t.run is not None and t.run.status == "ok":
                t.run.status = "error"
            yield from self._fail(t, _Fail("answer", "internal_error", _UNEXPECTED))

    def _audit_provider(self) -> ProviderConfig:
        """Proveedor a registrar: con `Router`, el principal de la cadena de respuesta."""
        if isinstance(self.gateway, Router):
            chain = self.gateway.for_task("answer").chain
            if chain:
                return chain[0].gateway.provider
            return ProviderConfig("none", "none")
        return self.gateway.provider

    @staticmethod
    def _stored(t: _Turn, event: Event) -> dict[str, Any]:
        """Evento tal como se guarda; el análisis lleva además los hechos con que se comprobó."""
        stored = event.to_dict()
        if event.type == "analysis" and t.analysis_facts is not None:
            stored["facts"] = t.analysis_facts
        return stored

    def _persist(self, t: _Turn) -> None:
        try:
            t.assistant.content = t.text
            t.assistant.events = [
                self._stored(t, e)
                for e in t.events
                if e.type not in ("answer.delta", "analysis.delta")
            ]
            self.session.add_all([t.user_message, t.assistant])
            if t.last_plan is not None:
                t.conversation.last_plan = t.last_plan
            # Auditoría: todo turno deja un registro, tenga o no consulta (solo conteos de filas).
            run, usage, conversation = t.run, t.usage, t.conversation
            if run is None:
                intent = (t.plan or {}).get("intent")
                run = _Run("llm" if intent == "sql" else "catalog", "error" if t.failed else "ok")
                if t.error_code is not None and not t.failed:
                    run.status = "rejected"
            provider = self._audit_provider()
            self.session.add(
                QueryRun(
                    message_id=t.assistant.id,
                    provider_id=self.provider_id,
                    api_key_id=self.api_key_id or conversation.api_key_id,
                    user_id=conversation.user_id,
                    external_user_id=conversation.external_user_id,
                    datasource_id=self.datasource.id,
                    role=self.role,
                    question=t.question,
                    plan=t.plan,
                    sql_candidate=t.sql_candidate,
                    provider_kind=provider.kind,
                    model=provider.model,
                    semantic_version=self.version,
                    error_code=t.error_code,
                    origin=run.origin,
                    sql_final=run.sql_final,
                    summary_table=run.summary_table,
                    filters_applied=dict(run.filters_applied),
                    row_count=run.row_count,
                    elapsed_ms=run.elapsed_ms,
                    tokens_in=usage.input_tokens,
                    tokens_out=usage.output_tokens,
                    cost_usd=Decimal(str(usage.cost_usd or 0.0)),
                    status=run.status,
                    executed_plan=t.last_plan if t.answered and not t.failed else None,
                    prompts=stored_prompts(self.privacy_log.entries[t.first_call :]),
                )
            )
            self.session.commit()
        except Exception:
            logger.exception("No se pudo guardar el turno %s", t.assistant.id)
            self.session.rollback()

    # ---------------------------------------------------------------- estados

    def _flow(self, t: _Turn) -> Iterator[Event]:
        conversation_id = str(t.conversation.id)
        yield Event(TurnStarted(turn_id=str(t.assistant.id), conversation_id=conversation_id))
        plan: Plan | None
        if self.saved_plan is not None:
            plan = self.saved_plan.model_copy(deep=True)
            t.plan = plan.model_dump(mode="json")
            yield _step("understand", "done", _SAVED)
        elif (plan := self._resume(t)) is None:
            plan = yield from self._understand(t)
        else:
            yield _step("understand", "done", _RESUMED)
        if plan.reasoning.strip():
            yield Event(Reasoning(text=plan.reasoning.strip()))
        if plan.intent == "out_of_scope":
            plan = yield from self._offer_breakdowns(t, plan)
        if plan.intent in ("explain", "out_of_scope"):
            refused = plan.intent == "out_of_scope"
            if refused:
                yield _step("understand", "warning", _INTENTS["out_of_scope"])
                t.error_code = "write_request" if asks_to_write(t.question) else "out_of_scope"
            yield from self._say(t, plan.answer or "", refused=refused)
            return
        if plan.intent == "clarify":
            plan = self._cap_clarification(t, plan)
        if plan.intent == "sql":
            yield from self._free_sql(t, plan)
        else:
            yield from self._metric(t, plan)

    def _offer_breakdowns(self, t: _Turn, plan: Plan) -> Generator[Event, None, Plan]:
        """«Ventas por color»: la métrica existe, así que se ofrecen sus desgloses.

        El plan lo rehace la IA, con sus filtros y su período: armarlo aquí perdería «en Medellín».
        """
        catalog = Catalog(self.model)
        visible = [m for m in catalog.metrics if catalog.is_metric_allowed(m, self.role)]
        metric = unknown_breakdown(catalog, visible, t.question)
        if metric is None:
            return plan
        original = t.plan
        reason = (
            f"La métrica «{metric.name}» existe y solo falta el desglose: responde con "
            '`intent = "metric"`, sus filtros, su período y la palabra del usuario en `dimensions`'
        )
        try:
            new = yield from self._replan(t, plan, _Fail("verify", "invalid_plan", reason))
        except _Fail:
            return plan
        if new.intent != "metric" or not new.dimensions:
            t.plan = original
            return plan
        return new

    def _resume(self, t: _Turn) -> Plan | None:
        """Si el usuario responde una aclaración, completa el plan pendiente sin volver a la IA."""
        if t.pending is None or t.prior_plan is None:
            return None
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
        # Si el reintento no da una consulta, se pregunta por otro desglose, ya sin el equivocado.
        table = item.field.partition(".")[0]
        plan.filters = [f for f in plan.filters if (f.field, f.value) != (item.field, item.value)]
        plan.dimensions = [d for d in plan.dimensions if d.partition(".")[0] != table]
        hidden = catalog.hidden_dimensions(verified.metric, self.role)
        allowed = [d for d in verified.metric.dimensions if d not in hidden]
        ask = dimension_question(verified.metric.name, str(item.value), allowed)
        either = _AskOrSql(ask.question, ask.options, ask.slot, "verify")
        either.reason = (
            f'{_level_reason(item, parent, path)}. Responde con `intent = "sql"`, con el cálculo, '
            "los filtros y el período de la métrica"
        )
        raise either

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
        period_repaired = repaired
        while True:
            yield _step("guard", "running")
            dialect = SQLGLOT_DIALECT[self.dialect]
            sql = real_division(self._climb(t.question, sql), dialect)
            sql = count_distinct(sql, self.model, t.question, dialect)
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
        return f"{_level_reason(item, parent, path)}."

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

    def _adjusted(self, t: _Turn, sql: str, guarded: GuardResult) -> GuardResult:
        """El SQL con valores reales y la fecha de hoy, validado otra vez; si no, el que ya pasó.

        `t.last_plan` conserva el original: una pregunta guardada se ajusta en cada ejecución. Y
        si la base falla, a la IA se le manda su propio SQL, sin valores leídos de los datos.
        """

        def search(query: str) -> list[str]:
            try:
                return self._search_values(query)
            except _Fail:  # columna que el rol no ve, o la base falló: el texto queda como estaba
                return []

        adjusted = adjust_sql(
            sql,
            self.model,
            SQLGLOT_DIALECT[self.dialect],
            local_date(self.model, self.now()),
            search if self.datasource.execute else None,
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

    def _role_filters(self) -> dict[str, list[str]]:
        role = next((r for r in self.model.security.roles if r.name == self.role), None)
        rules = role_row_filters(role) if role is not None else {}
        return {"role": [f"{table}: {condition}" for table, condition in rules.items()]}

    def _answer(self, t: _Turn, outcome: _Outcome) -> Iterator[Event]:
        """Responder: la IA redacta si el nivel de privacidad lo permite; si no, una plantilla."""
        yield _step("answer", "running")
        llm = self._llm("answer")
        # Con `schema` la respuesta sale siempre de la plantilla, sin IA.
        privacy: Privacy = "schema" if self.saved_plan is not None else self.privacy
        writer = AnswerWriter(llm, self.model, privacy, t.question)
        yield from writer.stream(outcome)
        t.usage += writer.usage
        if writer.warning is not None:
            yield _step("answer", "warning", writer.warning)
        for notice in self._notices(llm):
            yield _step("answer", "warning", notice)
        yield _step("answer", "done")
        yield from self._say(t, writer.text)
        t.answered = True
        if self.datasource.analysis and self.saved_plan is None:
            yield from self._analysis(t, outcome)

    def _analysis(self, t: _Turn, outcome: _Outcome) -> Iterator[Event]:
        """Análisis tras `answer` (ADR 0010): nunca rompe ni retrasa el turno ya respondido.

        Se emiten los `analysis.delta` y, al final, `analysis` con el texto comprobado o la
        plantilla. Si se corta el generador (cancelación o plazo) no se emite `analysis`.
        """
        if not outcome.executed:
            return
        llm = self._llm("analysis")
        hidden = frozenset(c.name for tb in self.model.tables for c in tb.columns if c.hidden)
        writer = AnalysisWriter(llm, self.model, self.privacy, t.question, hidden=hidden)
        try:
            for chunk in writer.stream(outcome):
                yield Event(AnalysisDelta(text=chunk))
        except Exception:
            logger.exception("Falló el análisis del turno %s; se omite", t.assistant.id)
            return
        finally:
            t.usage += writer.usage
        if writer.warning is not None:
            logger.warning("Análisis del turno %s: %s", t.assistant.id, writer.warning)
        if not writer.text:
            return
        t.analysis_facts = facts_payload(writer.facts)
        yield Event(Analysis(text=writer.text, source=writer.source))

    def _say(self, t: _Turn, text: str, *, refused: bool = False) -> Iterator[Event]:
        final = " ".join([text, *t.notes]) if t.notes else text
        t.text = final
        yield Event(Answer(text=final, refused=refused or None))

    def _ask(self, t: _Turn, ask: _Ask) -> Iterator[Event]:
        if ask.step is not None:
            yield _step(ask.step, "warning", ask.question.splitlines()[0])
        t.text = ask.question
        yield Event(ClarificationData(question=ask.question, options=ask.options, slot=ask.slot))

    def _fail(self, t: _Turn, fail: _Fail) -> Iterator[Event]:
        t.failed, t.error_code = True, fail.code
        if t.run is not None and t.run.status == "ok" and fail.code != "internal_error":
            t.run.status = "error"
        yield _step(fail.step, "error", fail.message)
        t.text = fail.message
        yield Event(ErrorData(code=fail.code, message=fail.message, recoverable=fail.recoverable))


# --------------------------------------------------------------------------- utilidades


def _step(step_id: str, status: StepStatus, detail: str | None = None) -> Event:
    return Event(Step(id=step_id, label=_LABELS[step_id], status=status, detail=detail))


_UNEXPECTED = "Ocurrió un error inesperado al procesar la pregunta."


def _begin_failed(conversation_id: str, started: float) -> Iterator[Event]:
    """Eventos de un turno que no pudo empezar (por ejemplo, la base de la app no responde)."""
    yield Event(TurnStarted(turn_id=str(uuid.uuid4()), conversation_id=conversation_id))
    yield _step("understand", "error", _UNEXPECTED)
    yield Event(ErrorData(code="internal_error", message=_UNEXPECTED, recoverable=True))
    yield Event(
        TurnCompleted(
            usage=UsageData(tokens_in=0, tokens_out=0, cost_usd=0.0),
            elapsed_ms=_ms(time.perf_counter() - started),
        )
    )


def _totals(usage: Usage) -> Totals:
    return Totals(usage.input_tokens, usage.output_tokens, usage.cost_usd or 0.0)


def _ms(seconds: float) -> int:
    return int(seconds * 1000)


def _load_plan(raw: dict[str, Any] | None) -> Plan | None:
    if not raw:
        return None
    try:
        return Plan.model_validate(raw)
    except ValidationError:
        return None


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
