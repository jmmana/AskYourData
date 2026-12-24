"""Pasos que confirman en la base los textos de una consulta a la medida."""

from app.agent.hierarchy import asked_level
from app.agent.levels import level_reason, with_levels
from app.agent.sql_period import period_hint
from app.agent.turn_queries import QuerySteps
from app.agent.turn_state import _Ask, _Fail, _Turn
from app.agent.unknown_values import (
    found_elsewhere,
    other_words,
    replace_value,
    same_letters,
    unknown_value,
    value_question,
)
from app.engine.dialects import SQLGLOT_DIALECT


class ValueSteps(QuerySteps):
    """Textos que la base no tiene y niveles de una jerarquía."""

    def _search_or_nothing(self, query: str) -> list[str]:
        try:
            return self._search_values(query)
        except _Fail:  # columna que el rol no ve, o la base falló
            return []

    def _load_levels(self, t: _Turn) -> None:
        """Los cargos o categorías por los que se puede subir, si el modelo no los trae."""
        if self.datasource.execute:
            self.model = with_levels(self.model, t.question, self._search_or_nothing)

    def _question_facts(self, t: _Turn) -> str | None:
        """Lo que ya se sabe de la pregunta sin la IA: las fechas del período y el nivel pedido."""
        facts = [period_hint(t.question, self.period_config, self.now())]
        asked = asked_level(self.model, t.question)
        if asked is not None and not self.model.metrics:  # con métricas, lo revisa `_verify`
            facts.append(f"{level_reason(*asked, None)}.")
        return " ".join(fact for fact in facts if fact) or None

    def _known_values(self, t: _Turn, sql: str, checked: str) -> tuple[str, str | None]:
        """El SQL con valores que existen, y qué corregir si el texto es de otra columna.

        `checked` es `sql` ya ajustado. Si nada dice lo mismo que ese texto, pregunta.
        """
        if self.saved_plan is not None or not self.datasource.execute:
            return sql, None
        dialect = SQLGLOT_DIALECT[self.dialect]
        unknown = unknown_value(checked, self.model, dialect, self._search_or_nothing)
        if unknown is None:
            return sql, None
        if (same := same_letters(unknown)) is not None:
            return replace_value(sql, self.model, dialect, unknown, same), None
        if other := found_elsewhere(unknown, self.model, self._search_or_nothing):
            return sql, (
                f"«{unknown.text}» no es un valor de {unknown.field}: está en {other}. Filtra por "
                "esa columna y une las tablas que hagan falta."
            )
        value, usage = other_words(self._llm("sql"), unknown)
        t.usage += usage
        if value is None:
            ask = value_question(unknown)
            raise _Ask(ask.question, ask.options, ask.slot, "guard")
        t.notes.append(f"Tomé «{unknown.text}» como «{value}».")
        return replace_value(sql, self.model, dialect, unknown, value), None
