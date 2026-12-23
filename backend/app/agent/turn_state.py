"""Estado de un turno del agente: lo que se va guardando y las señales que lo interrumpen."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agent.clarify import (
    Pending,
)
from app.agent.events import (
    Event,
    Origin,
    Step,
    StepStatus,
)
from app.agent.plan import Plan
from app.agent.planner import Turn
from app.db.models import Conversation, Message
from app.llm.gateway import Usage
from app.observability import Totals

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
_GUARD_OK = "Consulta revisada: solo lee datos permitidos"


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


# --------------------------------------------------------------------------- utilidades


def _step(step_id: str, status: StepStatus, detail: str | None = None) -> Event:
    return Event(Step(id=step_id, label=_LABELS[step_id], status=status, detail=detail))


def _totals(usage: Usage) -> Totals:
    return Totals(usage.input_tokens, usage.output_tokens, usage.cost_usd or 0.0)


def _ms(seconds: float) -> int:
    return int(seconds * 1000)
