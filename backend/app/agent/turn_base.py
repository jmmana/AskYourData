"""Base del turno: la fuente, el rol, la IA de cada tarea y los finales comunes."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, Literal, Self, cast

from opentelemetry.trace import Tracer
from sqlalchemy.orm import Session

from app.agent.events import (
    Answer,
    ClarificationData,
    ErrorData,
    Event,
)
from app.agent.plan import Plan
from app.agent.turn_state import _Ask, _Fail, _step, _Turn
from app.db.models import Datasource, User
from app.engine.dialects import Dialect
from app.engine.executor import (
    QueryExecutor,
    executor,
)
from app.engine.guard import (
    GuardCache,
    guards,
)
from app.engine.periods import PeriodConfig
from app.engine.rls import role_row_filters
from app.llm.gateway import Gateway
from app.llm.privacy import PrivacyGateway, PrivacyLog, parse_level
from app.llm.routing import LlmClient, Router, TaskGateway
from app.security.grants import ViewAs, resolve_access
from app.semantic.context import Privacy
from app.semantic.roles import with_roles
from app.semantic.schema import SemanticModel


class TurnBase:
    """Lo que comparten todos los pasos de un turno."""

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
        # Una base recién conectada no dice qué es cada columna: se deduce de su tipo y sus llaves.
        self.model = with_roles(model)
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
    ) -> Self:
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

    def _can_view_sql(self) -> bool:
        """Si el rol del turno puede ver el SQL; sin rol o rol sin declarar, sí (ver ADR 0012)."""
        role = next((r for r in self.model.security.roles if r.name == self.role), None)
        return role is None or role.can_view_sql

    def _role_filters(self) -> dict[str, list[str]]:
        role = next((r for r in self.model.security.roles if r.name == self.role), None)
        rules = role_row_filters(role) if role is not None else {}
        return {"role": [f"{table}: {condition}" for table, condition in rules.items()]}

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
