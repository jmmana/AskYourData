"""Análisis breve del resultado del turno (ADR 0010, tarea `analysis` de la pasarela).

El motor calcula los hechos (`app.engine.facts`); el modelo solo los redacta. Cada cifra del
texto se comprueba con la misma verificación que `answer` (`invented_figures`), ampliada con las
cifras de los hechos. Si la comprobación o la llamada fallan, o el nivel es `schema`, el texto
sale de una plantilla local que verbaliza los hechos sin modelo. Sin hechos que contar, no hay
análisis (`text` vacío). El análisis nunca bloquea el turno.

Este módulo es el punto de entrada para el orquestador (#250) y los eventos (#249): no emite
eventos, devuelve trozos de texto; el orquestador los envolverá en `analysis.delta`/`analysis`.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from app.agent.answer import (
    DEFAULT_LOCALE,
    Outcome,
    _period_label,
    _separators,
    escape_data,
    format_value,
    invented_figures,
    may_send_rows,
)
from app.engine.facts import Fact, compute_facts
from app.llm.gateway import GatewayError, Usage
from app.llm.routing import LlmClient
from app.semantic.context import Privacy
from app.semantic.schema import SemanticModel

PROMPT_PATH: Final = Path(__file__).parent / "prompts" / "analysis.md"
MAX_TEMPLATE_SENTENCES: Final = 5
_PRIORITY: Final = ("change", "trend", "top_share", "max", "min", "peak")

Source = Literal["llm", "template"]


def fact_numbers(facts: list[Fact]) -> list[float]:
    """Todas las cifras que los hechos autorizan a citar."""
    numbers: list[float] = []
    for fact in facts:
        if fact.value is not None:
            numbers.append(fact.value)
        numbers += [v for v in fact.detail.values() if isinstance(v, int | float)]
    return numbers


def facts_payload(facts: list[Fact]) -> list[dict[str, Any]]:
    """Hechos serializables para persistirlos con el turno (sin columnas ocultas)."""
    return [
        {
            "kind": f.kind,
            "column": f.column,
            "value": f.value,
            "label": f.label,
            "cells": [{"row": c.row, "column": c.column} for c in f.cells],
            "detail": f.detail,
        }
        for f in facts
    ]


# --------------------------------------------------------------------------- plantilla


def _pct(value: float, locale: str) -> str:
    _, decimal = _separators(locale)
    return f"{abs(value):.1f}".replace(".", decimal)


def _sentences(outcome: Outcome, facts: list[Fact], locale: str, currency: str | None) -> list[str]:
    columns = {f.column for f in facts if f.kind in ("max", "change")}
    metric = outcome.metric if len(columns) <= 1 else None

    def fmt(value: Any) -> str:
        return format_value(value, metric, locale=locale, currency=currency)

    out: list[tuple[int, str]] = []
    for f in facts:
        if f.kind not in _PRIORITY:
            continue
        rank = _PRIORITY.index(f.kind)
        col = f.column or "valor"
        d = f.detail
        if f.kind == "change" and f.value is not None:
            word = "más" if f.value >= 0 else "menos"
            ref = d.get("previous_label")
            text = (
                f"{col}: {f.label} fue {fmt(d['value'])}, {_pct(f.value, locale)} % {word} "
                f"que {ref} ({fmt(d['previous_value'])})."
            )
        elif f.kind == "trend" and f.value is not None and f.label in ("up", "down", "flat"):
            span = f"de {fmt(d['first'])} a {fmt(d['last'])}"
            if f.label == "flat":
                text = f"{col} se mantiene estable ({span})."
            else:
                word = "al alza" if f.label == "up" else "a la baja"
                text = f"{col} muestra tendencia {word}: {span} ({_pct(f.value, locale)} %)."
        elif f.kind == "top_share" and f.value is not None:
            text = (
                f"Los {int(d['n'] or 0)} principales ({f.label}) concentran "
                f"{_pct(f.value, locale)} % del total de {col}."
                if f.label
                else f"Los {int(d['n'] or 0)} mayores valores de {col} concentran "
                f"{_pct(f.value, locale)} % del total."
            )
        elif f.kind in ("max", "min") and f.value is not None:
            word = "mayor" if f.kind == "max" else "menor"
            where = f" ({f.label})" if f.label else ""
            text = f"El valor {word} de {col} es {fmt(f.value)}{where}."
        elif f.kind == "peak" and f.value is not None:
            word = "Pico" if d.get("direction") == "high" else "Valle"
            where = f" en {f.label}" if f.label else ""
            text = f"{word} atípico de {col}{where}: {fmt(f.value)}."
        else:
            continue
        out.append((rank, text))
    # Un max/min solo se dice si no hay hechos más informativos de esa medida.
    informative = [t for r, t in sorted(out, key=lambda p: p[0]) if r <= _PRIORITY.index("max")]
    rest = [t for r, t in sorted(out, key=lambda p: p[0]) if r > _PRIORITY.index("max")]
    return (informative + rest)[:MAX_TEMPLATE_SENTENCES]


def template_analysis(
    outcome: Outcome,
    facts: list[Fact],
    *,
    locale: str = DEFAULT_LOCALE,
    currency: str | None = None,
) -> str:
    """Análisis determinista que verbaliza los hechos. Vacío si no hay nada que decir."""
    if not outcome.executed or len(outcome.rows) < 2:
        return ""
    return " ".join(_sentences(outcome, facts, locale, currency))


# --------------------------------------------------------------------------- redacción


@dataclass
class AnalysisWriter:
    """Redacta el análisis de un turno; tras `stream`, `text`, `source`, `usage` y `warning`."""

    gateway: LlmClient
    model: SemanticModel
    privacy: Privacy
    question: str
    hidden: frozenset[str] = frozenset()
    text: str = ""
    source: Source = "template"
    usage: Usage = field(default_factory=Usage)
    warning: str | None = None
    facts: list[Fact] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.locale = self.model.settings.locale or DEFAULT_LOCALE
        self.currency = self.model.settings.currency

    def stream(self, outcome: Outcome) -> Iterator[str]:
        """Emite los trozos del texto de la IA y deja el análisis final en `text`.

        Con `schema` o si la IA falla no emite trozos: el texto es la plantilla. Si la IA
        redactó pero la comprobación de cifras falla, el consumidor debe reemplazar lo
        mostrado por `text` (que ya es la plantilla).
        """
        self.text, self.source, self.warning = "", "template", None
        self.facts = compute_facts(outcome.columns, outcome.rows, hidden=self.hidden)
        self.text = template_analysis(
            outcome, self.facts, locale=self.locale, currency=self.currency
        )
        if not self.text or self.privacy == "schema" or not outcome.executed:
            return
        drafted = ""
        try:
            for chunk in self.gateway.stream(self.messages(outcome)):
                if chunk.delta:
                    drafted += chunk.delta
                    yield chunk.delta
                if chunk.usage is not None:
                    self.usage += chunk.usage
        except GatewayError as exc:
            self.warning = f"{exc.message} Se usó el análisis de plantilla."
            return
        if not drafted.strip():
            return
        invented = invented_figures(
            drafted,
            outcome,
            locale=self.locale,
            currency=self.currency,
            extra=fact_numbers(self.facts),
        )
        if invented:
            self.warning = (
                f"El análisis de la IA citaba cifras que no están en los hechos "
                f"({', '.join(invented)}). Se usó el análisis de plantilla."
            )
            return
        self.text, self.source = drafted.strip(), "llm"

    def messages(self, outcome: Outcome) -> list[dict[str, str]]:
        """Prompt para la IA: hechos y, solo si `may_send_rows` lo permite, las filas."""
        lines: list[str] = []
        if outcome.metric is not None:
            lines.append(f"Métrica: {outcome.metric.label}")
        label = _period_label(outcome)
        if label:
            lines.append(f"Período: {label}")
        moneda = f", moneda {self.currency}" if self.currency else ""
        lines.append(f"Formato: locale {self.locale}{moneda}")
        lines.append(f"Columnas: {', '.join(c for c in outcome.columns if c not in self.hidden)}")
        for f in self.facts:
            lines.append(f"Hecho: {_describe(f)}")
        if may_send_rows(self.privacy, outcome):
            visible = [i for i, c in enumerate(outcome.columns) if c not in self.hidden]
            lines += [f"Fila: {[row[i] for i in visible]}" for row in outcome.rows]
        # Los valores vienen de la base: sin `<` ni `>` no pueden cerrar <resultado>.
        body = escape_data("\n".join(lines))
        return [
            {"role": "system", "content": PROMPT_PATH.read_text(encoding="utf-8")},
            {
                "role": "user",
                "content": (
                    f"<pregunta>{escape_data(self.question)}</pregunta>\n"
                    f"<resultado>\n{body}\n</resultado>"
                ),
            },
        ]


def _describe(fact: Fact) -> str:
    parts = [f"tipo={fact.kind}"]
    if fact.column:
        parts.append(f"columna={fact.column}")
    if fact.value is not None:
        parts.append(f"valor={fact.value:g}")
    if fact.label:
        parts.append(f"etiqueta={fact.label}")
    parts += [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in fact.detail.items()]
    return "; ".join(parts)
