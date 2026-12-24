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
from collections.abc import Generator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

from pydantic import ValidationError
from sqlalchemy import select

from app.agent.clarify import (
    pending_clarification,
    trailing_clarifications,
)
from app.agent.dimensions import (
    unknown_breakdown,
)
from app.agent.events import (
    Event,
    Reasoning,
    TurnCompleted,
    TurnStarted,
    UsageData,
)
from app.agent.plan import Plan
from app.agent.planner import Turn
from app.agent.turn_metric import MetricSteps
from app.agent.turn_record import _UNEXPECTED, RecordSteps, _begin_failed
from app.agent.turn_state import _Ask, _Fail, _Hidden, _ms, _step, _totals, _Turn
from app.agent.turn_understand import _INTENTS, UnderstandSteps
from app.agent.writes import asks_to_write
from app.db.models import Conversation, Message
from app.engine.catalog import (
    Catalog,
)
from app.observability import LogScope, metrics

logger = logging.getLogger(__name__)

_HISTORY_WINDOW = 12
_SAVED = "Pregunta guardada: se repite la misma consulta con los datos de hoy"
_RESUMED = "Completa la pregunta anterior con tu respuesta"


class Orchestrator(UnderstandSteps, MetricSteps, RecordSteps):
    """Un turno del agente sobre una fuente de datos, con el rol y los atributos del usuario.

    `url` es la URL de la fuente ya descifrada (la descifra quien llama). `context` es
    `{"user": {...}}` (ver `rls.build_user_context`): lo arma el backend, nunca la IA.
    """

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

    def _flow(self, t: _Turn) -> Iterator[Event]:
        conversation_id = str(t.conversation.id)
        yield Event(TurnStarted(turn_id=str(t.assistant.id), conversation_id=conversation_id))
        plan: Plan | None
        self._load_levels(t)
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


def _load_plan(raw: dict[str, Any] | None) -> Plan | None:
    if not raw:
        return None
    try:
        return Plan.model_validate(raw)
    except ValidationError:
        return None
