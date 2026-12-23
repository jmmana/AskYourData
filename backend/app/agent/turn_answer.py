"""Respuesta del turno: el texto y el análisis que redacta la IA con el resultado."""

import logging
from collections.abc import Iterator

from app.agent.analysis import AnalysisWriter, facts_payload
from app.agent.answer import AnswerWriter
from app.agent.answer import Outcome as _Outcome
from app.agent.events import (
    Analysis,
    AnalysisDelta,
    Event,
)
from app.agent.turn_base import TurnBase
from app.agent.turn_state import _step, _Turn
from app.semantic.context import Privacy

logger = logging.getLogger(__name__)


class AnswerSteps(TurnBase):
    """Pasos que redactan la respuesta."""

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
