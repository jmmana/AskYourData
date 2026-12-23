"""Registro del turno: observación, auditoría y lo que queda guardado en la conversación."""

import logging
import time
import uuid
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

from app.agent.events import (
    ClarificationData,
    ErrorData,
    Event,
    Step,
    TurnCompleted,
    TurnStarted,
    UsageData,
)
from app.agent.turn_base import TurnBase
from app.agent.turn_state import _ms, _Run, _step, _totals, _Turn
from app.db.models import QueryRun
from app.llm.gateway import ProviderConfig
from app.llm.privacy import stored_prompts
from app.llm.routing import Router
from app.observability import LogScope, TurnObserver

logger = logging.getLogger(__name__)

_UNEXPECTED = "Ocurrió un error inesperado al procesar la pregunta."


class RecordSteps(TurnBase):
    """Pasos que dejan constancia del turno."""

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
