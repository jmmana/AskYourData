"""Ejecuta los paneles de un tablero para enviarlos: sin IA y con los permisos de quien recibe."""

import logging
from dataclasses import dataclass, field
from typing import Any

from cryptography.fernet import MultiFernet
from sqlalchemy.orm import Session

from app.agent.events import Answer, ClarificationData, ErrorData, ResultData, SqlData, TurnStarted
from app.agent.forget import forget_result
from app.agent.orchestrator import Orchestrator
from app.api.errors import ApiError
from app.api.preview import load_model, resolve_identity
from app.api.saved_questions import saved_plan
from app.db.models import Conversation, SavedQuestion, User
from app.engine.builder import VALUE_ALIAS
from app.llm.routing import Router
from app.security.crypto import SecretKeyError, decrypt
from app.semantic.notes import with_notes

logger = logging.getLogger(__name__)

FAILED = "No se pudo consultar este panel."


@dataclass
class PanelResult:
    name: str
    period: str | None = None
    answer: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    locale: str | None = None
    problem: str | None = None


def run_panel(
    session: Session, user: User, saved: SavedQuestion, cipher: MultiFernet
) -> PanelResult:
    """El panel con los datos de ahora. Un fallo queda en `problem` y no detiene a los demás."""
    panel = PanelResult(saved.name)
    try:
        _run(session, user, saved, cipher, panel)
    except (ApiError, SecretKeyError) as exc:
        session.rollback()
        panel.problem = exc.message if isinstance(exc, ApiError) else FAILED
    except Exception:
        session.rollback()
        logger.exception("Falló un panel de un informe programado")
        panel.problem = FAILED
    return panel


def _run(
    session: Session, user: User, saved: SavedQuestion, cipher: MultiFernet, panel: PanelResult
) -> None:
    datasource, model, version = load_model(session, saved.datasource_id)
    role, context = resolve_identity(session, user, datasource, model, None)
    conversation = Conversation(
        user_id=user.id, datasource_id=datasource.id, title=saved.name[:60], hidden=True
    )
    plan = saved_plan(saved)
    # El motor llama «valor» a la cifra de una métrica: en un correo no se sabe cuál es.
    label = next((m.label for m in model.metrics if m.name == plan.metric), VALUE_ALIAS)
    orchestrator = Orchestrator(
        session,
        Router({}),
        datasource,
        with_notes(session, datasource.id, model, role),
        version,
        decrypt(datasource.url_encrypted, cipher),
        role=role,
        context=context,
        saved_plan=plan,
    )
    session.add(conversation)
    session.commit()
    turn_id = None
    for event in orchestrator.run(conversation, saved.name):
        data = event.data
        if isinstance(data, TurnStarted):
            turn_id = data.turn_id
        elif isinstance(data, SqlData) and data.period is not None:
            panel.period = data.period.label
        elif isinstance(data, ResultData):
            panel.rows = data.rows
            panel.columns = [label if c == VALUE_ALIAS else c for c in data.columns]
            panel.row_count, panel.locale = data.row_count, data.locale
        elif isinstance(data, Answer):
            panel.answer = data.text
        elif isinstance(data, ErrorData):
            panel.problem = data.message
        elif isinstance(data, ClarificationData):
            panel.problem = data.question
    forget_result(session, turn_id)
